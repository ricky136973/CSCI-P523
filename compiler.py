import sys
import ast
from ast import *
from utils import Begin, Goto, CProgram, generate_name
import x86_ast
from x86_ast import *
import os
from dataclasses import dataclass
from typing import TypeVar, Generic, Callable, Optional, Sequence
from graph import topological_sort
from dataflow_analysis import analyze_dataflow

FLAGS = {
    'partial_eval': True,
    'constant_propagation': True,
    'remove_jumps': True,
}

Binding = tuple[Name, expr]
Temporaries = list[Binding]

K = TypeVar('K')
V = TypeVar('V')
T = TypeVar('T')

if sys.version_info >= (3, 12):
    from priority_queue import PriorityQueue, KeyWithPosition
    from graph import DirectedAdjList, UndirectedAdjList
else:
    from priority_queue import \
        PriorityQueue as _PriorityQueue, \
        KeyWithPosition as _KeyWithPosition
    from graph import \
        DirectedAdjList as _DirectedAdjList, \
        UndirectedAdjList as _UndirectedAdjList

    class PriorityQueue(_PriorityQueue, Generic[K]):
        pass

    class KeyWithPosition(_KeyWithPosition, Generic[K]):
        pass

    class DirectedAdjList(_DirectedAdjList, Generic[V]):
        pass

    class UndirectedAdjList(_UndirectedAdjList, Generic[V]):
        pass


@dataclass
class Promise(Generic[T]):
    fun: Callable[[], T]
    _cache: Optional[T] = None

    def force(self) -> T:
        if self._cache is None:
            self._cache = self.fun()
        return self._cache


CC_TO_CMP: dict[str, Callable[[int, int], bool]] = {
    'e': int.__eq__,
    'ne': int.__ne__,
    'l': int.__lt__,
    'le': int.__le__,
    'g': int.__gt__,
    'ge': int.__ge__,
}


def bytereg_to_reg(bytereg: ByteReg) -> Reg:
    return Reg(f'r{bytereg.id[0]}x')


class Compiler:

    ############################################################################
    # Partial Eval
    ############################################################################

    def pe_neg(self, operand: expr) -> expr:
        match operand:
            case Constant(int(value)):
                return Constant(-value)
            case UnaryOp(USub(), e):
                return e
            case BinOp(Constant(int(value)), Add(), e):
                return BinOp(Constant(-value), Add(), self.pe_neg(e))
            case IfExp(test, body, orelse):
                return IfExp(test, self.pe_neg(body), self.pe_neg(orelse))
            case _:
                return UnaryOp(USub(), operand)

    def pe_add(self, left: expr, right: expr) -> expr:
        match left, right:
            case Constant(int(value_left)), Constant(int(value_right)):
                return Constant(value_left + value_right)
            case (Constant(0), e) | (e, Constant(0)):
                return e
            case (
                Constant(int(value_left)),
                BinOp(Constant(int(value_right)), Add(), e)
            ) | (
                BinOp(Constant(int(value_left)), Add(), e),
                Constant(int(value_right))
            ):
                value = value_left + value_right
                return BinOp(Constant(value), Add(), e) if value != 0 else e
            case e, Constant(int(value)):
                return BinOp(Constant(value), Add(), e)
            case (
                BinOp(Constant(int(value_left)), Add(), e_left),
                BinOp(Constant(int(value_right)), Add(), e_right)
            ):
                return BinOp(
                    Constant(value_left + value_right),
                    Add(),
                    BinOp(e_left, Add(), e_right)
                )
            case _:
                return BinOp(left, Add(), right)

    def pe_sub(self, left: expr, right: expr) -> expr:
        return self.pe_add(left, self.pe_neg(right))

    def pe_not_boolop(self, op: boolop) -> boolop:
        match op:
            case And():
                return Or()
            case Or():
                return And()
            case _:
                raise Exception(
                    f"pe_not_boolop: unexpected {repr(op)}"
                )

    def pe_not_cmp(self, op: cmpop) -> cmpop:
        match op:
            case Eq():
                return NotEq()
            case NotEq():
                return Eq()
            case Lt():
                return GtE()
            case LtE():
                return Gt()
            case Gt():
                return LtE()
            case GtE():
                return Lt()
            case _:
                raise Exception(
                    f"pe_not_cmp: unexpected {repr(op)}"
                )

    def pe_not(self, operand: expr) -> expr:
        match operand:
            case Constant(bool(value)):
                return Constant(not value)
            case UnaryOp(Not(), operand):
                return operand
            case BoolOp(op, values):
                return BoolOp(
                    self.pe_not_boolop(op),
                    [self.pe_not(value) for value in values]
                )
            case Compare(left, [op], [right]):
                return Compare(left, [self.pe_not_cmp(op)], [right])
            case IfExp(test, body, orelse):
                return IfExp(test, self.pe_not(body), self.pe_not(orelse))
            case _:
                return UnaryOp(Not(), operand)

    def pe_unaryop(self, op: unaryop, operand: expr) -> expr:
        match op:
            case USub():
                return self.pe_neg(operand)
            case Not():
                return self.pe_not(operand)
            case _:
                return UnaryOp(op, operand)

    def pe_binop(self, op: operator, left: expr, right: expr) -> expr:
        match op:
            case Add():
                return self.pe_add(left, right)
            case Sub():
                return self.pe_sub(left, right)
            case _:
                return BinOp(left, op, right)

    def pe_and(self, left: expr, right: expr) -> expr:
        match left, right:
            case (Constant(False), _) | (BinOp(And(), [_, Constant(False)]), _):
                return left
            case (Constant(True), e) | (e, Constant(True)):
                return e
            case _:
                return BoolOp(And(), [left, right])

    def pe_or(self, left: expr, right: expr) -> expr:
        match left, right:
            case (Constant(True), _) | (BinOp(Or(), [_, Constant(True)]), _):
                return left
            case (Constant(False), e) | (e, Constant(False)):
                return e
            case _:
                return BoolOp(Or(), [left, right])

    def pe_boolop(self, op: boolop, left: expr, right: expr) -> expr:
        match op:
            case And():
                return self.pe_and(left, right)
            case Or():
                return self.pe_or(left, right)
            case _:
                return BoolOp(op, [left, right])

    def pe_cmp_const(self, left: int, op: cmpop, right: int) -> bool:
        match op:
            case Eq():
                return left == right
            case NotEq():
                return left != right
            case Lt():
                return left < right
            case LtE():
                return left <= right
            case Gt():
                return left > right
            case GtE():
                return left >= right
            case _:
                raise Exception(
                    f"pe_cmp_const: unexpected {repr(op)}"
                )

    def pe_cmp(self, left: expr, op: cmpop, right: expr) -> expr:
        match left, right:
            case Constant(int(value_left)), Constant(int(value_right)):
                return Constant(
                    self.pe_cmp_const(value_left, op, value_right)
                )
            case _:
                return Compare(left, [op], [right])

    def pe_ifexp(self, test: expr, body: expr, orelse: expr) -> expr:
        match test:
            case Constant(bool(value)):
                return body if value else orelse
            case UnaryOp(Not(), operand):
                return IfExp(operand, orelse, body)
            case _:
                return IfExp(test, body, orelse)

    def pe_exp(self, e: expr) -> expr:
        match e:
            case UnaryOp(op, operand):
                return self.pe_unaryop(op, self.pe_exp(operand))
            case BinOp(left, op, right):
                return self.pe_binop(op, self.pe_exp(left), self.pe_exp(right))
            case BoolOp(op, values):
                left = self.pe_exp(values[0])
                for right in values[1:]:
                    left = self.pe_boolop(op, left, self.pe_exp(right))
                return left
            case Compare(left, [op], [right]):
                return self.pe_cmp(
                    self.pe_sub(self.pe_exp(left), self.pe_exp(right)),
                    op,
                    Constant(0)
                )
            case Compare(left, ops, comparators):
                return Compare(self.pe_exp(left), ops, [
                    self.pe_exp(comparator) for comparator in comparators
                ])
            case IfExp(test, body, orelse):
                return self.pe_ifexp(
                    self.pe_exp(test),
                    self.pe_exp(body),
                    self.pe_exp(orelse)
                )
            case _:
                return e

    def pe_stmt(self, s: stmt) -> stmt:
        match s:
            case Expr(Call(Name('print'), [arg])):
                return Expr(Call(Name('print'), [self.pe_exp(arg)]))
            case Expr(value):
                return Expr(self.pe_exp(value))
            case Assign([Name(id)], value):
                return Assign([Name(id)], self.pe_exp(value))
            case If(test, body, orelse):
                return If(
                    self.pe_exp(test),
                    [self.pe_stmt(s) for s in body],
                    [self.pe_stmt(s) for s in orelse]
                )
            case While(test, body, orelse):
                return While(
                    self.pe_exp(test),
                    [self.pe_stmt(s) for s in body],
                    [self.pe_stmt(s) for s in orelse]
                )
            case _:
                raise Exception(
                    f"pe_stmt: unexpected {repr(s)}"
                )

    if FLAGS['partial_eval']:
        def partial_eval(self, p: Module) -> Module:
            return Module([
                self.pe_stmt(s) for s in p.body
            ])

    ############################################################################
    # Shrink
    ############################################################################

    def shrink_boolop(self, op: boolop, left: expr, right: expr) -> expr:
        match op:
            case And():
                return IfExp(left, right, Constant(False))
            case Or():
                return IfExp(left, Constant(True), right)
            case _:
                raise Exception(
                    f"shrink_boolop: unexpected {repr(op)}"
                )

    def shrink_exp(self, e: expr) -> expr:
        match e:
            case Call(func, args):
                return Call(func, [self.shrink_exp(arg) for arg in args])
            case UnaryOp(op, operand):
                return UnaryOp(op, self.shrink_exp(operand))
            case BinOp(left, op, right):
                return BinOp(self.shrink_exp(left), op, self.shrink_exp(right))
            case BoolOp(op, values):
                left = self.shrink_exp(values[0])
                for right in values[1:]:
                    left = self.shrink_boolop(op, left, self.shrink_exp(right))
                return left
            case Compare(left, ops, comparators):
                return Compare(self.shrink_exp(left), ops, [
                    self.shrink_exp(comparator) for comparator in comparators
                ])
            case IfExp(test, body, orelse):
                return IfExp(
                    self.shrink_exp(test),
                    self.shrink_exp(body),
                    self.shrink_exp(orelse)
                )
            case _:
                return e

    def shrink_stmt(self, s: stmt) -> stmt:
        match s:
            case Expr(value):
                return Expr(self.shrink_exp(value))
            case Assign(targets, value):
                return Assign(targets, self.shrink_exp(value))
            case If(test, body, orelse):
                return If(
                    self.shrink_exp(test),
                    [self.shrink_stmt(s) for s in body],
                    [self.shrink_stmt(s) for s in orelse]
                )
            case While(test, body, orelse):
                return While(
                    self.shrink_exp(test),
                    [self.shrink_stmt(s) for s in body],
                    [self.shrink_stmt(s) for s in orelse]
                )
            case _:
                raise Exception(
                    f"shrink_stmt: unexpected {repr(s)}"
                )

    def shrink(self, p: Module) -> Module:
        return Module([
            self.shrink_stmt(s) for s in p.body
        ])

    ############################################################################
    # Remove Complex Operands
    ############################################################################

    def rco_atom(
        self, e: expr, tmps: Temporaries, need_atomic: bool
    ) -> tuple[expr, Temporaries]:
        if need_atomic:
            tmp = Name(generate_name('tmp'))
            return tmp, tmps + [(tmp, e)]
        else:
            return e, tmps

    def rco_exp(self, e: expr, need_atomic: bool) -> tuple[expr, Temporaries]:
        match e:
            case Constant() | Name():
                return e, []
            case Call(Name('input_int'), []):
                return self.rco_atom(e, [], need_atomic)
            case UnaryOp(op, operand):
                operand, tmps = self.rco_exp(operand, True)
                return self.rco_atom(
                    UnaryOp(op, operand), tmps, need_atomic
                )
            case BinOp(left, op, right):
                left, tmps_left = self.rco_exp(left, True)
                right, tmps_right = self.rco_exp(right, True)
                return self.rco_atom(
                    BinOp(left, op, right),
                    tmps_left + tmps_right,
                    need_atomic
                )
            case Compare(left, [op], [right]):
                left, tmps_left = self.rco_exp(left, True)
                right, tmps_right = self.rco_exp(right, True)
                return self.rco_atom(
                    Compare(left, [op], [right]),
                    tmps_left + tmps_right,
                    need_atomic
                )
            case IfExp(test, body, orelse):
                test, tmps = self.rco_exp(test, False)
                body, tmps_body = self.rco_exp(body, need_atomic)
                body = Begin(
                    [Assign([tmp], e) for tmp, e in tmps_body], body
                )
                orelse, tmps_orelse = self.rco_exp(orelse, need_atomic)
                orelse = Begin(
                    [Assign([tmp], e) for tmp, e in tmps_orelse], orelse
                )
                return self.rco_atom(
                    IfExp(test, body, orelse), tmps, need_atomic
                )
            case _:
                raise Exception(
                    f"rco_exp: unexpected {repr(e)}"
                )

    def rco_stmt(self, s: stmt) -> list[stmt]:
        match s:
            case Expr(Call(Name('print'), [arg])):
                arg, tmps = self.rco_exp(arg, True)
                return [
                    *[Assign([tmp], e) for tmp, e in tmps],
                    Expr(Call(Name('print'), [arg]))
                ]
            case Expr(value):
                value, tmps = self.rco_exp(value, False)
                return [
                    *[Assign([tmp], e) for tmp, e in tmps],
                    Expr(value)
                ]
            case Assign([Name(id)], value):
                value, tmps = self.rco_exp(value, False)
                return [
                    *[Assign([tmp], e) for tmp, e in tmps],
                    Assign([Name(id)], value)
                ]
            case If(test, body, orelse):
                test, tmps = self.rco_exp(test, False)
                return [If(
                    Begin([Assign([tmp], e) for tmp, e in tmps], test),
                    [s for s in body for s in self.rco_stmt(s)],
                    [s for s in orelse for s in self.rco_stmt(s)]
                )]
            case While(test, body, orelse):
                test, tmps = self.rco_exp(test, False)
                return [While(
                    Begin([Assign([tmp], e) for tmp, e in tmps], test),
                    [s for s in body for s in self.rco_stmt(s)],
                    [s for s in orelse for s in self.rco_stmt(s)]
                )]
            case _:
                raise Exception(
                    f"rco_stmt: unexpected {repr(s)}"
                )

    def remove_complex_operands(self, p: Module) -> Module:
        return Module([
            s for s in p.body for s in self.rco_stmt(s)
        ])

    ############################################################################
    # Explicate Control
    ############################################################################

    def create_block(
        self,
        promise: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]]
    ) -> Promise[list[stmt]]:
        @Promise
        def delay() -> list[stmt]:
            ss = promise.force()
            match ss:
                case [Goto()]:
                    return ss
                case _:
                    label = label_name(generate_name('block'))
                    basic_blocks[label] = ss
                    return [Goto(label)]
        return delay

    def explicate_effect(
        self,
        e: expr,
        cont: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]]
    ) -> Promise[list[stmt]]:
        match e:
            case Call():
                return Promise(lambda: [Expr(e), *cont.force()])
            case IfExp(test, body, orelse):
                goto = self.create_block(cont, basic_blocks)
                body = self.explicate_effect(body, goto, basic_blocks)
                orelse = self.explicate_effect(orelse, goto, basic_blocks)
                return self.explicate_pred(test, body, orelse, basic_blocks)
            case Begin(body, result):
                return self.explicate_stmts(
                    body,
                    self.explicate_effect(result, cont, basic_blocks),
                    basic_blocks
                )
            case _:
                return cont

    def explicate_assign(
        self,
        value: expr,
        target: expr,
        cont: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]]
    ) -> Promise[list[stmt]]:
        match value:
            case IfExp(test, body, orelse):
                goto = self.create_block(cont, basic_blocks)
                body = self.explicate_assign(
                    body, target, goto, basic_blocks
                )
                orelse = self.explicate_assign(
                    orelse, target, goto, basic_blocks
                )
                return self.explicate_pred(test, body, orelse, basic_blocks)
            case Begin(body, result):
                return self.explicate_stmts(
                    body,
                    self.explicate_assign(result, target, cont, basic_blocks),
                    basic_blocks
                )
            case _:
                return Promise(lambda: [Assign([target], value), *cont.force()])

    def explicate_pred(
        self,
        test: expr,
        body: Promise[list[stmt]],
        orelse: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]]
    ) -> Promise[list[stmt]]:
        match test:
            case Constant(bool(value)):
                return body if value else orelse
            case UnaryOp(Not(), operand):
                return self.explicate_pred(operand, orelse, body, basic_blocks)
            case Compare():
                goto_body = self.create_block(body, basic_blocks)
                goto_orelse = self.create_block(orelse, basic_blocks)
                return Promise(
                    lambda: [If(test, goto_body.force(), goto_orelse.force())]
                )
            case IfExp(test_inner, body_inner, orelse_inner):
                goto_body = self.create_block(body, basic_blocks)
                goto_orelse = self.create_block(orelse, basic_blocks)
                body_inner = self.explicate_pred(
                    body_inner, goto_body, goto_orelse, basic_blocks
                )
                orelse_inner = self.explicate_pred(
                    orelse_inner, goto_body, goto_orelse, basic_blocks
                )
                return self.explicate_pred(
                    test_inner, body_inner, orelse_inner, basic_blocks
                )
            case Begin(body_inner, result):
                goto_body = self.create_block(body, basic_blocks)
                goto_orelse = self.create_block(orelse, basic_blocks)
                return self.explicate_stmts(
                    body_inner,
                    self.explicate_pred(
                        result, goto_body, goto_orelse, basic_blocks
                    ),
                    basic_blocks
                )
            case _:
                return Promise(lambda: [If(
                    Compare(test, [NotEq()], [Constant(False)]),
                    self.create_block(body, basic_blocks).force(),
                    self.create_block(orelse, basic_blocks).force()
                )])

    def explicate_stmt(
        self,
        s: stmt,
        cont: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]]
    ) -> Promise[list[stmt]]:
        match s:
            case Expr(value):
                return self.explicate_effect(value, cont, basic_blocks)
            case Assign([target], value):
                return self.explicate_assign(value, target, cont, basic_blocks)
            case If(test, body, orelse):
                goto = self.create_block(cont, basic_blocks)
                return self.explicate_pred(
                    test,
                    self.explicate_stmts(body, goto, basic_blocks),
                    self.explicate_stmts(orelse, goto, basic_blocks),
                    basic_blocks
                )
            case While(test, body, orelse):
                label = label_name(generate_name('block'))
                start = Promise[list[stmt]](lambda: [Goto(label)])
                goto = self.create_block(cont, basic_blocks)
                basic_blocks[label] = self.explicate_pred(
                    test,
                    self.explicate_stmts(body, start, basic_blocks),
                    self.explicate_stmts(orelse, goto, basic_blocks),
                    basic_blocks
                ).force()
                return start
            case _:
                raise Exception(
                    f"explicate_stmt: unexpected {repr(s)}"
                )

    def explicate_stmts(
        self,
        ss: list[stmt],
        cont: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]]
    ) -> Promise[list[stmt]]:
        body = cont
        for s in reversed(ss):
            body = self.explicate_stmt(s, body, basic_blocks)
        return body

    def explicate_control(self, p: Module) -> CProgram:
        @Promise
        def cont() -> list[stmt]:
            return [Return(Constant(0))]
        basic_blocks = {}
        basic_blocks[label_name('start')] = self.explicate_stmts(
            p.body, cont, basic_blocks
        ).force()
        return CProgram(basic_blocks)

    ############################################################################
    # Select Instructions
    ############################################################################

    # The expression e passed to select_arg should furthermore be an atom.
    # (But there is no type for atoms, so the type of e is given as expr.)
    def select_arg(self, e: expr) -> x86_ast.arg:
        match e:
            case Constant(int(value)):
                return Immediate(int(value))
            case Name(id):
                return Variable(id)
            case _:
                raise Exception(
                    f"select_arg: unexpected {repr(e)}"
                )

    def select_op(self, op: operator) -> str:
        match op:
            case Add():
                return 'addq'
            case Sub():
                return 'subq'
            case _:
                raise Exception(
                    f"select_op: unexpected {repr(op)}"
                )

    def select_cmp(self, op: cmpop) -> str:
        match op:
            case Eq():
                return 'e'
            case NotEq():
                return 'ne'
            case Lt():
                return 'l'
            case LtE():
                return 'le'
            case Gt():
                return 'g'
            case GtE():
                return 'ge'
            case _:
                raise Exception(
                    f"select_cmp: unexpected {repr(op)}"
                )

    def select_exp(self, e: expr) -> list[instr]:
        match e:
            case Constant() | Name():
                return [
                    Instr('movq', [self.select_arg(e), Reg('rax')])
                ]
            case Call(Name('input_int'), []):
                return [
                    Callq('read_int', 0)
                ]
            case UnaryOp(USub(), operand):
                return [
                    Instr('movq', [self.select_arg(operand), Reg('rax')]),
                    Instr('negq', [Reg('rax')])
                ]
            case UnaryOp(Not(), operand):
                return [
                    Instr('movq', [self.select_arg(operand), Reg('rax')]),
                    Instr('xorq', [Immediate(1), Reg('rax')])
                ]
            case BinOp(left, op, right):
                return [
                    Instr('movq', [self.select_arg(left), Reg('rax')]),
                    Instr(
                        self.select_op(op),
                        [self.select_arg(right), Reg('rax')]
                    )
                ]
            case Compare(left, [op], [right]):
                return [
                    Instr(
                        'cmpq',
                        [self.select_arg(right), self.select_arg(left)]
                    ),
                    Instr('set' + self.select_cmp(op), [ByteReg('al')]),
                    Instr('movzbq', [ByteReg('al'), Reg('rax')])
                ]
            case _:
                raise Exception(
                    f"select_exp: unexpected {repr(e)}"
                )

    def select_assign(self, id: str, value: expr) -> list[instr]:
        match value:
            case Name(id_src) if id_src == id:
                return []
            case Constant(int()) | Name():
                return [Instr('movq', [self.select_arg(value), Variable(id)])]
            case UnaryOp(Not(), Name(id_src)) if id_src == id:
                return [Instr('xorq', [Immediate(1), Variable(id)])]
            case (
                BinOp(Name(id_src), op, e) |
                BinOp(e, Add() as op, Name(id_src))
            ) if id_src == id:
                return [Instr(
                    self.select_op(op),
                    [self.select_arg(e), Variable(id)]
                )]
            case Compare(left, [op], [right]):
                return [
                    Instr(
                        'cmpq', [self.select_arg(right), self.select_arg(left)]
                    ),
                    Instr(
                        'set' + self.select_cmp(op), [ByteReg('al')]
                    ),
                    Instr('movzbq', [ByteReg('al'), Variable(id)])
                ]
            case _:
                return [
                    *self.select_exp(value),
                    Instr('movq', [Reg('rax'), Variable(id)])
                ]

    def select_stmt(self, s: stmt) -> list[instr]:
        match s:
            case Expr(Call(Name('print'), [arg])):
                return [
                    Instr('movq', [self.select_arg(arg), Reg('rdi')]),
                    Callq('print_int', 1)
                ]
            case Expr(value):
                return self.select_exp(value)
            case Assign([Name(id)], value):
                return self.select_assign(id, value)
            case Return(value):
                return [
                    *self.select_exp(Constant(0) if value is None else value),
                    Jump(label_name('conclusion'))
                ]
            case Goto(label):
                return [Jump(label)]
            case If(Compare(left, [op], [right]), [Goto(body)], [Goto(orelse)]):
                return [
                    Instr(
                        'cmpq', [self.select_arg(right), self.select_arg(left)]
                    ),
                    JumpIf(self.select_cmp(op), body),
                    Jump(orelse)
                ]
            case _:
                raise Exception(
                    f"select_stmt: unexpected {repr(s)}"
                )

    def select_block(self, ss: list[stmt]) -> list[instr]:
        return [i for s in ss for i in self.select_stmt(s)]

    def select_instructions(self, p: CProgram) -> X86Program:
        return X86Program({
            l: self.select_block(ss)
            for l, ss in p.body.items()
        })

    ############################################################################
    # Constant Propagation
    ############################################################################

    def cp_arg(
        self, a: x86_ast.arg, const: dict[location, Optional[Immediate]]
    ) -> x86_ast.arg:
        match a:
            case location() if a in const:
                imm = const[a]
                return imm if imm is not None else a
            case _:
                return a

    def cp_instr_arith_src(
        self,
        instr: str,
        args: tuple[x86_ast.arg, ...],
        const: dict[location, Optional[Immediate]]
    ) -> tuple[x86_ast.arg, ...]:
        src = tuple([self.cp_arg(arg, const) for arg in args])
        match instr:
            case 'movq':
                return src[0],
            case 'movzbq':
                assert isinstance(src[0], ByteReg)
                return bytereg_to_reg(src[0]),
            case instr if instr.startswith('set'):
                return self.cp_arg(Reg('rflags'), const),
            case _:
                return src

    def cp_instr_arith_dst(
        self,
        instr: str,
        args: tuple[x86_ast.arg, ...]
    ) -> location:
        match instr:
            case 'cmpq':
                return Reg('rflags')
            case instr if instr.startswith('set'):
                assert isinstance(args[-1], ByteReg)
                return bytereg_to_reg(args[-1])
            case _:
                assert isinstance(args[-1], location)
                return args[-1]

    def cp_instr_arith(
        self,
        instr: str,
        args: tuple[x86_ast.arg, ...],
        const: dict[location, Optional[Immediate]]
    ) -> Optional[Instr]:
        if instr == 'retq':
            return Instr(instr, args)
        src = self.cp_instr_arith_src(instr, args, const)
        dst = self.cp_instr_arith_dst(instr, args)
        if instr != 'pushq':
            const[dst] = None
        match instr:
            case 'movq' | 'movzbq':
                src0, = src
                if isinstance(src0, Immediate):
                    imm = src0
                    const[dst] = imm
                    return Instr('movq', [imm, dst])
                return Instr(instr, [src0, dst])
            case 'addq':
                src0, src1 = src
                if isinstance(src0, Immediate):
                    if isinstance(src1, Immediate):
                        imm = Immediate(src1.value + src0.value)
                        const[dst] = imm
                        return Instr('movq', [imm, dst])
                    elif src0.value == 0:
                        return None
                return Instr(instr, [src0, dst])
            case 'subq':
                src0, src1 = src
                if isinstance(src0, Immediate):
                    if isinstance(src1, Immediate):
                        imm = Immediate(src1.value - src0.value)
                        const[dst] = imm
                        return Instr('movq', [imm, dst])
                    elif src0.value == 0:
                        return None
                return Instr(instr, [src0, dst])
            case 'xorq':
                src0, src1 = src
                if isinstance(src0, Immediate):
                    if isinstance(src1, Immediate):
                        imm = Immediate(src1.value ^ src0.value)
                        const[dst] = imm
                        return Instr('movq', [imm, dst])
                    elif src0.value == 0:
                        return None
                return Instr(instr, [src0, dst])
            case 'negq':
                src0, = src
                if isinstance(src0, Immediate):
                    imm = Immediate(-src0.value)
                    const[dst] = imm
                    return Instr('movq', [imm, dst])
                return Instr(instr, [dst])
            case 'cmpq':
                src0, src1 = src
                if isinstance(src0, Immediate) and isinstance(src1, Immediate):
                    const[dst] = Immediate(int(src1.value) - int(src0.value))
                    return None
                return Instr(instr, [src0, src1])
            case instr if instr.startswith('set'):
                cc = instr[3:]
                src0, = src
                if isinstance(src0, Immediate):
                    imm = Immediate(CC_TO_CMP[cc](src0.value, 0))
                    const[dst] = imm
                    return Instr('movq', [imm, dst])
                return Instr(instr, [dst])
            case 'pushq':
                return Instr(instr, [src[0]])
            case _:
                return Instr(instr, args)

    def cp_instr(
        self, i: instr, const: dict[location, Optional[Immediate]]
    ) -> Optional[instr]:
        match i:
            case Instr(instr, args):
                return self.cp_instr_arith(instr, args, const)
            case Callq():
                for id in [
                    'rax', 'rcx', 'rdx', 'rsi', 'rdi',
                    'r8', 'r9', 'r10', 'r11'
                ]:
                    const[Reg(id)] = None
                return i
            case JumpIf(cc, label):
                if Reg('rflags') in const:
                    rflags = const[Reg('rflags')]
                    if rflags is None:
                        return i
                    flag = CC_TO_CMP[cc](rflags.value, 0)
                    return Jump(label) if flag else None
                return i
            case _:
                return i

    def cp_block(
        self, instrs: list[instr], const: dict[location, Optional[Immediate]]
    ) -> list[instr]:
        return [
            i
            for i in [self.cp_instr(i, const) for i in instrs]
            if i is not None
        ]

    def constant_propagation(self, p: X86Program) -> X86Program:
        if isinstance(p.body, list):
            return X86Program(self.cp_block(p.body, {}))
        g = DirectedAdjList[str]()
        for l, instrs in p.body.items():
            g.add_vertex(l)
            for i in instrs:
                match i:
                    case Jump(k) | JumpIf(_, k): g.add_edge(l, k)

        def transfer(
            l: str,
            const: dict[location, Optional[Immediate]],
            consts: dict[str, dict[location, Optional[Immediate]]]
        ) -> dict[location, Optional[Immediate]]:
            assert isinstance(p.body, dict)
            if l not in p.body:
                return const
            self.cp_block(p.body[l], const)
            consts[l] = const
            return const

        consts = {}
        analyze_dataflow(
            g,
            lambda l, const: transfer(l, const, consts),
            {},
            lambda lhs, rhs: lhs | {
                k: v if k not in lhs or lhs[k] == v else None
                for k, v in rhs.items()
            }
        )
        return X86Program({
            l: self.cp_block(instrs, consts[l])
            for l, instrs in p.body.items()
        })

    ############################################################################
    # Liveness Analysis
    ############################################################################

    def uncover_read(self, i: instr) -> set[location]:
        match i:
            case Instr(instr, _) if instr.startswith('set'):
                return set()
            case Instr('movzbq', [ByteReg(id), _]):
                return {bytereg_to_reg(ByteReg(id))}
            case Instr(instr, args):
                srcs = [args[0]] if instr == 'movq' else args
                return {src for src in srcs if isinstance(src, location)}
            case Callq(_, num_args):
                return {
                    Reg(id) for id in [
                        'rdi', 'rsi', 'rdx', 'rcx', 'r8', 'r9'
                    ][:num_args]
                }
            case _:
                return set()

    def uncover_write(self, i: instr) -> set[location]:
        match i:
            case Instr('cmp', args):
                return set()
            case Instr(instr, [ByteReg(id)]) if instr.startswith('set'):
                return {bytereg_to_reg(ByteReg(id))}
            case Instr(_, args):
                dst = args[-1] if len(args) > 0 else None
                return {dst} if isinstance(dst, location) else set()
            case Callq(_, _):
                return {
                    Reg(id) for id in [
                        'rax', 'rcx', 'rdx', 'rsi', 'rdi',
                        'r8', 'r9', 'r10', 'r11'
                    ]
                }
            case _:
                return set()

    def uncover_live_instr(
        self, i: instr, after: set[location]
    ) -> set[location]:
        return after - self.uncover_write(i) | self.uncover_read(i)

    def uncover_live_block(
        self, instrs: list[instr], after: set[location]
    ) -> tuple[set[location], list[tuple[instr, set[location]]]]:
        afters = [
            after := self.uncover_live_instr(i, after)
            for i in reversed(instrs)
        ]
        afters.reverse()
        afters = afters[1:] + [set()]
        return after, list(zip(instrs, afters))

    def uncover_live(
        self, p: X86Program
    ) -> list[tuple[instr, set[location]]]:
        if isinstance(p.body, list):
            return self.uncover_live_block(p.body, set())[1]
        g = DirectedAdjList[str]()
        for l, instrs in p.body.items():
            g.add_vertex(l)
            for i in instrs:
                match i:
                    case Jump(k) | JumpIf(_, k): g.add_edge(k, l)

        def transfer(
            l: str,
            after: set[location],
            afters: dict[str, list[tuple[instr, set[location]]]]
        ) -> set[location]:
            assert isinstance(p.body, dict)
            if l not in p.body:
                return after
            before, afters[l] = self.uncover_live_block(p.body[l], after)
            return before

        afters = {}
        analyze_dataflow(
            g, lambda l, after: transfer(l, after, afters), set(), set.__or__
        )
        return sum(afters.values(), [])

    ############################################################################
    # Build Interference
    ############################################################################

    def build_interference_instr(
        self, i: instr, after: set[location]
    ) -> set[tuple[location, location]]:
        match i:
            case Instr('movq', [src, _]) if isinstance(src, location):
                return {
                    (d, v)
                    for d in self.uncover_write(i) for v in after
                    if v != d and v != src
                }
            case Instr('movzbq', [ByteReg(id), _]):
                src = Reg(f'r{id[0]}x')
                return {
                    (d, v)
                    for d in self.uncover_write(i) for v in after
                    if v != d and v != src
                }
            case _:
                return {
                    (d, v)
                    for d in self.uncover_write(i) for v in after
                    if v != d
                }

    def build_interference(
        self, instrs: list[tuple[instr, set[location]]]
    ) -> UndirectedAdjList[location]:
        g = UndirectedAdjList[location]()
        for i, after in instrs:
            for u, v in self.build_interference_instr(i, after):
                g.add_edge(u, v)
        return g

    ############################################################################
    # Allocate Registers
    ############################################################################

    def build_move(
        self, instrs: list[tuple[instr, set[location]]]
    ) -> UndirectedAdjList[location]:
        m = UndirectedAdjList[location]()
        for i, _ in instrs:
            if isinstance(i, Instr) and i.instr == 'movq':
                src, dst = i.args
                if isinstance(src, location) and isinstance(dst, location):
                    m.add_edge(src, dst)
        return m

    def color_graph(
        self,
        g: UndirectedAdjList[location],
        m: UndirectedAdjList[location],
        vars: set[Variable]
    ) -> dict[Variable, int]:
        REG = {
            'rcx': 0, 'rdx': 1, 'rsi': 2, 'rdi': 3, 'r8': 4, 'r9': 5,
            'r10': 6, 'rbx': 7, 'r12': 8, 'r13': 9, 'r14': 10,
            'rax': -1, 'rsp': -2, 'rbp': -3, 'r11': -4, 'r15': -5
        }
        sat = {v: set[int]() for v in vars}
        for u in g.vertices():
            if isinstance(u, Reg) and u.id in REG and (c := REG[u.id]) >= 0:
                for v in g.adjacent(u):
                    if isinstance(v, Variable):
                        sat[v].add(c)

        color = {}

        def get_color(u: location) -> Optional[int]:
            match u:
                case Reg(id):
                    return REG[id] if REG[id] >= 0 else None
                case Variable():
                    return color[u] if u in color else None

        def bias(u: Variable) -> Optional[int]:
            if u not in m.vertices():
                return None
            bias = None
            for v in m.adjacent(u):
                c = get_color(v)
                if c is not None and c not in sat[u]:
                    bias = c if bias is None else min(bias, c)
            return bias

        def less(
            upos: KeyWithPosition[Variable],
            vpos: KeyWithPosition[Variable]
        ) -> bool:
            u, v = upos.key, vpos.key
            sat_u, sat_v = len(sat[u]), len(sat[v])
            if sat_u != sat_v:
                return sat_u < sat_v
            bias_u, bias_v = bias(u), bias(v)
            if bias_u is None:
                return True
            if bias_v is None:
                return False
            return bias_u > bias_v

        q = PriorityQueue(less)
        for v in vars:
            q.push(v)
        while not q.empty():
            u = q.pop()
            c = 0
            while c in sat[u]:
                c += 1
            c_bias = bias(u)
            if c_bias is not None and (c_bias < 11 or c >= 11):
                c = c_bias
            color[u] = c
            for v in g.adjacent(u):
                if isinstance(v, Variable):
                    sat[v].add(c)
                    q.increase_key(v)
        return color

    def allocate_registers(
        self, instrs: list[tuple[instr, set[location]]]
    ) -> dict[Variable, x86_ast.arg]:
        REG = [
            'rcx', 'rdx', 'rsi', 'rdi', 'r8', 'r9',
            'r10', 'rbx', 'r12', 'r13', 'r14'
        ]
        N = len(REG)
        g = self.build_interference(instrs)
        m = self.build_move(instrs)
        vars = {
            a
            for i, _ in instrs if isinstance(i, Instr)
            for a in i.args if isinstance(a, Variable)
        }
        color = self.color_graph(g, m, vars)
        return {
            v: Reg(REG[c]) if c < N else Deref('rbp', -8 * (c - N + 5))
            for v, c in color.items()
        }

    ############################################################################
    # Assign Homes
    ############################################################################

    def assign_homes_arg(
        self, a: x86_ast.arg, home: dict[Variable, x86_ast.arg]
    ) -> x86_ast.arg:
        return home[a] if isinstance(a, Variable) and a in home else a

    def assign_homes_instr(
        self, i: instr, home: dict[Variable, x86_ast.arg]
    ) -> instr:
        return Instr(i.instr, [
            self.assign_homes_arg(a, home) for a in i.args
        ]) if isinstance(i, Instr) else i

    def assign_homes_block(
        self, instrs: list[instr], home: dict[Variable, x86_ast.arg]
    ) -> list[instr]:
        return [self.assign_homes_instr(i, home) for i in instrs]

    def assign_homes(self, p: X86Program) -> X86Program:
        if FLAGS['constant_propagation']:
            p = self.constant_propagation(p)
            print("## constant_propagation\n", file=sys.stderr)
            print(p, file=sys.stderr)
            print("## assign_homes\n", file=sys.stderr)
        home = self.allocate_registers(self.uncover_live(p))
        return X86Program(dict([
            (l, self.assign_homes_block(instrs, home))
            for l, instrs in p.body.items()
        ])) if isinstance(p.body, dict) else X86Program(
            self.assign_homes_block(p.body, home)
        )

    ############################################################################
    # Patch Instructions
    ############################################################################

    def patch_instr(self, i: instr) -> list[instr]:
        match i:
            case Instr('movq', [src, dst]) if src == dst:
                return []
            case Instr(
                'movq', [Immediate(value), Deref(reg_dst, offset_dst)]
            ) if value < -2**31 or value > 2**31 - 1:
                return [
                    Instr('movq', [Immediate(value), Reg('rax')]),
                    Instr('movq', [Reg('rax'), Deref(reg_dst, offset_dst)])
                ]
            case Instr('movzbq', [src, Deref(reg_dst, offset_dst)]):
                return [
                    Instr('movzbq', [src, Reg('rax')]),
                    Instr('movq', [Reg('rax'), Deref(reg_dst, offset_dst)])
                ]
            case Instr('cmpq', [src, Immediate(value)]):
                return [
                    Instr('movq', [Immediate(value), Reg('rax')]),
                    Instr('cmpq', [src, Reg('rax')])
                ]
            case Instr(instr, [
                Deref(reg_src, offset_src),
                Deref(reg_dst, offset_dst)
            ]):
                return [
                    Instr('movq', [Deref(reg_src, offset_src), Reg('rax')]),
                    Instr(instr, [Reg('rax'), Deref(reg_dst, offset_dst)])
                ]
            case _:
                return [i]

    def patch_instructions(self, p: X86Program) -> X86Program:
        return X86Program(dict([
            (l, [i for i in instrs for i in self.patch_instr(i)])
            for l, instrs in p.body.items()
        ])) if isinstance(p.body, dict) else X86Program([
            i for i in p.body for i in self.patch_instr(i)
        ])

    ############################################################################
    # Remove Jumps
    ############################################################################

    def remove_jumps(self, p: X86Program) -> X86Program:
        if isinstance(p.body, list):
            return p
        g = DirectedAdjList[str]()
        for l, instrs in p.body.items():
            g.add_vertex(l)
            for i in instrs:
                match i:
                    case Jump(k) | JumpIf(_, k): g.add_edge(k, l)
                    case _: pass
        for l in topological_sort(g):
            if l not in p.body or len(g.adjacent(l)) != 1:
                continue
            k = g.adjacent(l)[0]
            match p.body[k][-1]:
                case Jump(_l) if _l == l:
                    p.body[k] = p.body[k][:-1] + p.body[l]
                    del p.body[l]
        return p

    ############################################################################
    # Prelude & Conclusion
    ############################################################################

    def stack_space_block(self, instrs: list[instr]) -> int:
        stack_space = 32
        for i in instrs:
            if isinstance(i, Instr):
                for a in i.args:
                    if isinstance(a, Deref) and a.reg == 'rbp':
                        stack_space = max(stack_space, -a.offset)
        return stack_space + stack_space % 16 - 32

    def stack_space(self, p: X86Program) -> int:
        return max(
            self.stack_space_block(instrs)
            for instrs in p.body.values()
        ) if isinstance(p.body, dict) else self.stack_space_block(p.body)

    def used_callee_block(self, instrs: list[instr]) -> list[Reg]:
        ids = {
            a.id
            for i in instrs if isinstance(i, Instr)
            for a in i.args if isinstance(a, Reg)
        }
        return [
            Reg(id)
            for id in ['rbx', 'r12', 'r13', 'r14']
            if id in ids
        ]

    def used_callee(self, p: X86Program) -> list[Reg]:
        return list({
            a
            for instrs in p.body.values() if isinstance(p.body, dict)
            for a in self.used_callee_block(instrs)
        }) if isinstance(p.body, dict) else self.used_callee_block(p.body)

    def prelude_and_conclusion(self, p: X86Program) -> X86Program:
        used_callee = self.used_callee(p)
        stack_space = self.stack_space(p)
        offset = stack_space if stack_space != 0 else len(used_callee) % 2 * 8
        if isinstance(p.body, list):
            p.body = {label_name('start'): p.body}
        p.body[label_name('main')] = [
            Instr('pushq', [Reg('rbp')]),
            Instr('movq', [Reg('rsp'), Reg('rbp')]),
            *[Instr('pushq', [a]) for a in used_callee],
            Instr('subq', [Immediate(offset), Reg('rsp')]),
            Jump(label_name('start'))
        ]
        p.body[label_name('conclusion')] = [
            Instr('addq', [Immediate(offset), Reg('rsp')]),
            *[Instr('popq', [a]) for a in reversed(used_callee)],
            Instr('popq', [Reg('rbp')]),
            Instr('retq', [])
        ]
        if FLAGS['remove_jumps']:
            print("## prelude_and_conclusion\n", file=sys.stderr)
            print(p, file=sys.stderr)
            p = self.remove_jumps(p)
            print("## remove_jumps\n", file=sys.stderr)
        return p
