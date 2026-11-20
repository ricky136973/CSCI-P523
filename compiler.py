import ast
import os
import sys
from ast import *
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Generic,
    Optional,
    Protocol,
    TypeVar,
    cast,
    runtime_checkable,
)

import x86_ast
from dataflow_analysis import analyze_dataflow
from graph import topological_sort
from utils import (
    Allocate,
    AllocateArray,
    Begin,
    BoolType,
    Collect,
    CProgramDefs,
    FunRef,
    GlobalValue,
    Goto,
    IntType,
    ListType,
    TailCall,
    TupleType,
    Type,
    VoidType,
    generate_name,
)
from x86_ast import *

FLAGS = {
    'partial_eval': True,
    'constant_propagation': True,
    'remove_jumps': True,
}

Binding = tuple[Name, expr]
Temporaries = list[Binding]


class CFunctionDef(FunctionDef):
    args: list[tuple[str, Type]]  # type: ignore
    body: dict[str, list[stmt]]  # type: ignore
    returns: Optional[Type]  # type: ignore
    var_types: dict[str, Type]

    def __init__(
        self,
        name: str,
        args: list[tuple[str, Type]],
        body: dict[str, list[stmt]],
        returns: Optional[Type],
        var_types: dict[str, Type] = {},
    ):
        super().__init__(
            name, cast(Any, args), cast(Any, body), [], returns
        )
        self.var_types = var_types


class X86FunctionDef(CFunctionDef):
    body: dict[str, list[instr]]  # type: ignore
    used_callee: list[Reg] = []
    stack_space: int = 0
    root_space: int = 0

    def __init__(
        self,
        name: str,
        body: dict[str, list[instr]],
        var_types: dict[str, Type] = {},
    ):
        super().__init__(
            name, [], cast(Any, body), IntType(), var_types
        )


K = TypeVar('K')
V = TypeVar('V')
T = TypeVar('T')

if sys.version_info >= (3, 12):
    from graph import DirectedAdjList, UndirectedAdjList
    from priority_queue import KeyWithPosition, PriorityQueue
else:
    from graph import DirectedAdjList as _DirectedAdjList
    from graph import UndirectedAdjList as _UndirectedAdjList
    from priority_queue import KeyWithPosition as _KeyWithPosition
    from priority_queue import PriorityQueue as _PriorityQueue

    class PriorityQueue(_PriorityQueue, Generic[K]):
        pass

    class KeyWithPosition(_KeyWithPosition, Generic[K]):
        pass

    class DirectedAdjList(_DirectedAdjList, Generic[V]):
        pass

    class UndirectedAdjList(_UndirectedAdjList, Generic[V]):
        pass

PARAM_REGS = [
    'rdi', 'rsi', 'rdx', 'rcx', 'r8', 'r9'
]

CALLER_SAVED_REGS = [
    'rax', 'rcx', 'rdx', 'rsi', 'rdi', 'r8', 'r9', 'r10', 'r11'
]

CALLEE_SAVED_REGS = [
    'rsp', 'rbp', 'rbx', 'r12', 'r13', 'r14', 'r15'
]

ROOT_TYPES = (
    TupleType, ListType
)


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


@runtime_checkable
class HasType(Protocol):
    has_type: Type


def typeof(e: expr) -> Type:
    assert isinstance(e, HasType)
    return e.has_type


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
                BinOp(Constant(int(value_right)), Add(), e),
            ) | (
                BinOp(Constant(int(value_left)), Add(), e),
                Constant(int(value_right)),
            ):
                value = value_left + value_right
                return BinOp(Constant(value), Add(), e) if value != 0 else e
            case e, Constant(int(value)):
                return BinOp(Constant(value), Add(), e)
            case (
                BinOp(Constant(int(value_left)), Add(), e_left),
                BinOp(Constant(int(value_right)), Add(), e_right),
            ):
                return BinOp(
                    Constant(value_left + value_right),
                    Add(),
                    BinOp(e_left, Add(), e_right),
                )
            case _:
                return BinOp(left, Add(), right)

    def pe_sub(self, left: expr, right: expr) -> expr:
        return self.pe_add(left, self.pe_neg(right))

    def pe_mul(self, left: expr, right: expr) -> expr:
        match left, right:
            case Constant(int(value_left)), Constant(int(value_right)):
                return Constant(value_left * value_right)
            case (Constant(-1), e) | (e, Constant(-1)):
                return self.pe_neg(e)
            case (Constant(1), e) | (e, Constant(1)):
                return e
            case (Constant(0), _) | (_, Constant(0)):
                return Constant(0)
            case _:
                return BinOp(left, Mult(), right)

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
            case Is():
                return IsNot()
            case IsNot():
                return Is()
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
                    [self.pe_not(value) for value in values],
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
            case Mult():
                return self.pe_mul(left, right)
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
            case Constant() | Name():
                return e
            case Call(func, args):
                return Call(
                    self.pe_exp(func), [self.pe_exp(arg) for arg in args]
                )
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
                    Constant(0),
                )
            case Compare(left, ops, comparators):
                return Compare(self.pe_exp(left), ops, [
                    self.pe_exp(comparator) for comparator in comparators
                ])
            case IfExp(test, body, orelse):
                return self.pe_ifexp(
                    self.pe_exp(test),
                    self.pe_exp(body),
                    self.pe_exp(orelse),
                )
            case Tuple(elts, ctx):
                return Tuple([self.pe_exp(elt) for elt in elts], ctx)
            case List(elts, ctx):
                return List([self.pe_exp(elt) for elt in elts], ctx)
            case Subscript(value, slice, ctx):
                return Subscript(
                    self.pe_exp(value), self.pe_exp(slice), ctx
                )
            case _:
                raise Exception(
                    f"pe_exp: unexpected {repr(e)}"
                )

    def pe_stmt(self, s: stmt) -> stmt:
        match s:
            case Expr(value):
                return Expr(self.pe_exp(value))
            case Assign(targets, value):
                return Assign(targets, self.pe_exp(value))
            case If(test, body, orelse):
                return If(
                    self.pe_exp(test),
                    [self.pe_stmt(s) for s in body],
                    [self.pe_stmt(s) for s in orelse],
                )
            case While(test, body, orelse):
                return While(
                    self.pe_exp(test),
                    [self.pe_stmt(s) for s in body],
                    [self.pe_stmt(s) for s in orelse],
                )
            case Return(value):
                return s if value is None else Return(self.pe_exp(value))
            case FunctionDef(name, args, body, decorator_list, returns):
                return FunctionDef(
                    name,
                    args,
                    [self.pe_stmt(s) for s in body],
                    decorator_list,
                    returns,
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
            case Constant() | Name():
                return e
            case Call(func, args):
                return Call(
                    self.shrink_exp(func),
                    [self.shrink_exp(arg) for arg in args],
                )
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
                    self.shrink_exp(orelse),
                )
            case Tuple(elts, ctx):
                return Tuple([self.shrink_exp(elt) for elt in elts], ctx)
            case List(elts, ctx):
                return List([self.shrink_exp(elt) for elt in elts], ctx)
            case Subscript(value, slice, ctx):
                return Subscript(
                    self.shrink_exp(value), self.shrink_exp(slice), ctx
                )
            case _:
                raise Exception(
                    f"shrink_exp: unexpected {repr(e)}"
                )

    def shrink_stmt(self, s: stmt) -> stmt:
        match s:
            case Expr(value):
                return Expr(self.shrink_exp(value))
            case Assign(targets, value):
                return Assign(
                    [self.shrink_exp(target) for target in targets],
                    self.shrink_exp(value),
                )
            case If(test, body, orelse):
                return If(
                    self.shrink_exp(test),
                    [self.shrink_stmt(s) for s in body],
                    [self.shrink_stmt(s) for s in orelse],
                )
            case While(test, body, orelse):
                return While(
                    self.shrink_exp(test),
                    [self.shrink_stmt(s) for s in body],
                    [self.shrink_stmt(s) for s in orelse],
                )
            case Return(value):
                return s if value is None else Return(self.shrink_exp(value))
            case _:
                raise Exception(
                    f"shrink_stmt: unexpected {repr(s)}"
                )

    def shrink(self, p: Module) -> Module:
        defs: list[stmt] = [
            FunctionDef(
                f.name,
                f.args,
                [self.shrink_stmt(stmt) for stmt in f.body],
                f.decorator_list,
                f.returns,
            )
            for f in p.body if isinstance(f, FunctionDef)
        ]
        body = [
            self.shrink_stmt(s)
            for s in p.body if not isinstance(s, FunctionDef)
        ] + [Return(Constant(0))]
        return Module([
            *defs,
            FunctionDef('main', cast(Any, []), body, [], IntType()),
        ])

    ############################################################################
    # Reveal Functions
    ############################################################################

    def get_env(self, p: Module) -> dict[str, FunctionDef]:
        return {
            f.name: f for f in p.body if isinstance(f, FunctionDef)
        }

    def rf_exp(self, e: expr, env: dict[str, FunctionDef]) -> expr:
        match e:
            case Name(id) if id in env:
                f = env[id]
                return FunRef(f.name, len(cast(Any, f.args)))
            case Constant() | Name():
                return e
            case Call(func, args):
                return Call(
                    self.rf_exp(func, env),
                    [self.rf_exp(arg, env) for arg in args],
                )
            case UnaryOp(op, operand):
                return UnaryOp(op, self.rf_exp(operand, env))
            case BinOp(left, op, right):
                return BinOp(
                    self.rf_exp(left, env), op, self.rf_exp(right, env)
                )
            case BoolOp(op, values):
                return BoolOp(
                    op, [self.rf_exp(value, env) for value in values]
                )
            case Compare(left, ops, comparators):
                return Compare(self.rf_exp(left, env), ops, [
                    self.rf_exp(comparator, env) for comparator in comparators
                ])
            case IfExp(test, body, orelse):
                return IfExp(
                    self.rf_exp(test, env),
                    self.rf_exp(body, env),
                    self.rf_exp(orelse, env),
                )
            case Tuple(elts, ctx):
                return Tuple([self.rf_exp(elt, env) for elt in elts], ctx)
            case List(elts, ctx):
                return List([self.rf_exp(elt, env) for elt in elts], ctx)
            case Subscript(value, slice, ctx):
                return Subscript(
                    self.rf_exp(value, env), self.rf_exp(
                        slice, env), ctx
                )
            case _:
                raise Exception(
                    f"rf_exp: unexpected {repr(e)}"
                )

    def rf_stmt(self, s: stmt, env: dict[str, FunctionDef]) -> stmt:
        match s:
            case Expr(value):
                return Expr(self.rf_exp(value, env))
            case Assign(targets, value):
                return Assign(
                    [self.rf_exp(target, env) for target in targets],
                    self.rf_exp(value, env),
                )
            case If(test, body, orelse):
                return If(
                    self.rf_exp(test, env),
                    [self.rf_stmt(s, env) for s in body],
                    [self.rf_stmt(s, env) for s in orelse],
                )
            case While(test, body, orelse):
                return While(
                    self.rf_exp(test, env),
                    [self.rf_stmt(s, env) for s in body],
                    [self.rf_stmt(s, env) for s in orelse],
                )
            case Return(value):
                return s if value is None else Return(self.rf_exp(value, env))
            case FunctionDef(name, args, body, decorator_list, returns):
                return FunctionDef(
                    name,
                    args,
                    [self.rf_stmt(s, env) for s in body],
                    decorator_list,
                    returns,
                )
            case _:
                raise Exception(
                    f"rf_stmt: unexpected {repr(s)}"
                )

    def reveal_functions(self, p: Module) -> Module:
        env = self.get_env(p)
        return Module([
            self.rf_stmt(s, env) for s in p.body
        ])

    ############################################################################
    # Overload Resolution
    ############################################################################

    def resolve_exp(self, e: expr) -> expr:
        match e:
            case Constant() | Name() | FunRef():
                return e
            case Call(Name('len'), [arg]):
                ty = typeof(arg)
                arg = self.resolve_exp(arg)
                return Call(
                    Name('array_len' if isinstance(ty, ListType) else 'len'),
                    [arg],
                )
            case Call(func, args):
                return Call(
                    self.resolve_exp(func),
                    [self.resolve_exp(arg) for arg in args],
                )
            case UnaryOp(op, operand):
                return UnaryOp(op, self.resolve_exp(operand))
            case BinOp(left, op, right):
                return BinOp(
                    self.resolve_exp(left), op, self.resolve_exp(right)
                )
            case BoolOp(op, values):
                return BoolOp(
                    op, [self.resolve_exp(value) for value in values]
                )
            case Compare(left, ops, comparators):
                return Compare(self.resolve_exp(left), ops, [
                    self.resolve_exp(comparator) for comparator in comparators
                ])
            case IfExp(test, body, orelse):
                return IfExp(
                    self.resolve_exp(test),
                    self.resolve_exp(body),
                    self.resolve_exp(orelse),
                )
            case Tuple(elts, ctx):
                return Tuple([self.resolve_exp(elt) for elt in elts], ctx)
            case List(elts, ctx):
                return List([self.resolve_exp(elt) for elt in elts], ctx)
            case Subscript(value, slice, Load()):
                ty = typeof(value)
                value = self.resolve_exp(value)
                slice = self.resolve_exp(slice)
                return (
                    Call(Name('array_load'), [value, slice])
                    if isinstance(ty, ListType) else
                    Subscript(value, slice, Load())
                )
            case _:
                raise Exception(
                    f"resolve_exp: unexpected {repr(e)}"
                )

    def resolve_stmt(self, s: stmt) -> stmt:
        match s:
            case Expr(value):
                return Expr(self.resolve_exp(value))
            case Assign([Subscript(target, slice, Store())], value):
                ty = typeof(target)
                target = self.resolve_exp(target)
                slice = self.resolve_exp(slice)
                value = self.resolve_exp(value)
                return (
                    Expr(Call(Name('array_store'), [target, slice, value]))
                    if isinstance(ty, ListType) else
                    Assign([Subscript(target, slice, Store())], value)
                )
            case Assign(targets, value):
                return Assign(
                    [self.resolve_exp(target) for target in targets],
                    self.resolve_exp(value),
                )
            case If(test, body, orelse):
                return If(
                    self.resolve_exp(test),
                    [self.resolve_stmt(s) for s in body],
                    [self.resolve_stmt(s) for s in orelse],
                )
            case While(test, body, orelse):
                return While(
                    self.resolve_exp(test),
                    [self.resolve_stmt(s) for s in body],
                    [self.resolve_stmt(s) for s in orelse],
                )
            case Return(value):
                return s if value is None else Return(self.resolve_exp(value))
            case FunctionDef(name, args, body, decorator_list, returns):
                return FunctionDef(
                    name,
                    args,
                    [self.resolve_stmt(s) for s in body],
                    decorator_list,
                    returns,
                )
            case _:
                raise Exception(
                    f"resolve_stmt: unexpected {repr(s)}"
                )

    def resolve(self, p: Module) -> Module:
        return Module([
            self.resolve_stmt(s) for s in p.body
        ])

    ############################################################################
    # Bounds Checking
    ############################################################################

    def cb_exp(self, e: expr) -> expr:
        match e:
            case Constant() | Name() | FunRef():
                return e
            case Call(Name('array_load'), [value, slice]):
                array = Name(generate_name('array'))
                index = Name(generate_name('index'))
                result = Name(generate_name('result'))
                return Begin([
                    Assign([array], self.cb_exp(value)),
                    Assign([index], self.cb_exp(slice)),
                    If(
                        Compare(index, [GtE()], [Constant(0)]),
                        [
                            If(
                                Compare(index, [Lt()], [
                                    Call(Name('array_len'), [array])
                                ]),
                                [Assign(
                                    [result],
                                    Call(Name('array_load'), [array, index]),
                                )],
                                [Expr(Call(Name('exit'), []))],
                            ),
                        ],
                        [Expr(Call(Name('exit'), []))],
                    ),
                ], result)
            case Call(Name('array_store'), [target, slice, value]):
                array = Name(generate_name('array'))
                index = Name(generate_name('index'))
                result = Name(generate_name('result'))
                return Begin([
                    Assign([array], self.cb_exp(target)),
                    Assign([index], self.cb_exp(slice)),
                    Assign([result], self.cb_exp(value)),
                    If(
                        Compare(index, [GtE()], [Constant(0)]),
                        [
                            If(
                                Compare(index, [Lt()], [
                                    Call(Name('array_len'), [array])
                                ]),
                                [Expr(Call(Name('array_store'), [
                                    array, index, result
                                ]))],
                                [Expr(Call(Name('exit'), []))],
                            ),
                        ],
                        [Expr(Call(Name('exit'), []))],
                    ),
                ], Constant(0))
            case Call(func, args):
                return Call(
                    self.cb_exp(func),
                    [self.cb_exp(arg) for arg in args],
                )
            case UnaryOp(op, operand):
                return UnaryOp(op, self.cb_exp(operand))
            case BinOp(left, op, right):
                return BinOp(self.cb_exp(left), op, self.cb_exp(right))
            case BoolOp(op, values):
                return BoolOp(op, [self.cb_exp(value) for value in values])
            case Compare(left, ops, comparators):
                return Compare(self.cb_exp(left), ops, [
                    self.cb_exp(comparator) for comparator in comparators
                ])
            case IfExp(test, body, orelse):
                return IfExp(
                    self.cb_exp(test),
                    self.cb_exp(body),
                    self.cb_exp(orelse),
                )
            case Tuple(elts, ctx):
                return Tuple([self.cb_exp(elt) for elt in elts], ctx)
            case List(elts, ctx):
                return List([self.cb_exp(elt) for elt in elts], ctx)
            case Subscript(value, slice, ctx):
                return Subscript(self.cb_exp(value), self.cb_exp(slice), ctx)
            case _:
                raise Exception(
                    f"cb_exp: unexpected {repr(e)}"
                )

    def cb_stmt(self, s: stmt) -> stmt:
        match s:
            case Expr(value):
                return Expr(self.cb_exp(value))
            case Assign(targets, value):
                return Assign(
                    [self.cb_exp(target) for target in targets],
                    self.cb_exp(value),
                )
            case If(test, body, orelse):
                return If(
                    self.cb_exp(test),
                    [self.cb_stmt(s) for s in body],
                    [self.cb_stmt(s) for s in orelse],
                )
            case While(test, body, orelse):
                return While(
                    self.cb_exp(test),
                    [self.cb_stmt(s) for s in body],
                    [self.cb_stmt(s) for s in orelse],
                )
            case Return(value):
                return s if value is None else Return(self.cb_exp(value))
            case FunctionDef(name, args, body, decorator_list, returns):
                return FunctionDef(
                    name,
                    args,
                    [self.cb_stmt(s) for s in body],
                    decorator_list,
                    returns,
                )
            case _:
                raise Exception(
                    f"cb_stmt: unexpected {repr(s)}"
                )

    def check_bounds(self, p: Module) -> Module:
        return Module([
            self.cb_stmt(s) for s in p.body
        ])

    ############################################################################
    # Limit Functions
    ############################################################################

    def limit_exp(self, e: expr) -> expr:
        match e:
            case Constant() | Name() | FunRef():
                return e
            case Call(func, args):
                if len(args) > 6:
                    args = [*args[:5], Tuple(args[5:], Load())]
                return Call(
                    self.limit_exp(func),
                    [self.limit_exp(arg) for arg in args],
                )
            case UnaryOp(op, operand):
                return UnaryOp(op, self.limit_exp(operand))
            case BinOp(left, op, right):
                return BinOp(
                    self.limit_exp(left), op, self.limit_exp(right)
                )
            case BoolOp(op, values):
                return BoolOp(
                    op, [self.limit_exp(value) for value in values]
                )
            case Compare(left, ops, comparators):
                return Compare(self.limit_exp(left), ops, [
                    self.limit_exp(comparator) for comparator in comparators
                ])
            case IfExp(test, body, orelse):
                return IfExp(
                    self.limit_exp(test),
                    self.limit_exp(body),
                    self.limit_exp(orelse),
                )
            case Tuple(elts, ctx):
                return Tuple([self.limit_exp(elt) for elt in elts], ctx)
            case List(elts, ctx):
                return List([self.limit_exp(elt) for elt in elts], ctx)
            case Subscript(value, slice, ctx):
                return Subscript(
                    self.limit_exp(value), self.limit_exp(slice), ctx
                )
            case _:
                raise Exception(
                    f"limit_exp: unexpected {repr(e)}"
                )

    def limit_stmt(self, s: stmt) -> stmt:
        match s:
            case Expr(value):
                return Expr(self.limit_exp(value))
            case Assign(targets, value):
                return Assign(
                    [self.limit_exp(target) for target in targets],
                    self.limit_exp(value),
                )
            case If(test, body, orelse):
                return If(
                    self.limit_exp(test),
                    [self.limit_stmt(s) for s in body],
                    [self.limit_stmt(s) for s in orelse],
                )
            case While(test, body, orelse):
                return While(
                    self.limit_exp(test),
                    [self.limit_stmt(s) for s in body],
                    [self.limit_stmt(s) for s in orelse],
                )
            case Return(value):
                return s if value is None else Return(self.limit_exp(value))
            case FunctionDef(name, args, body, decorator_list, returns):
                args = cast(list[tuple[str, Type]], args)
                if len(args) > 6:
                    body = [
                        Assign(
                            [Name(id)],
                            Subscript(Name('args'), Constant(i), Load()),
                        )
                        for i, (id, _) in enumerate(args[5:])
                    ] + body
                    args = [
                        *args[:5],
                        ('args', TupleType([ty for _, ty in args[5:]])),
                    ]
                return FunctionDef(
                    name,
                    cast(Any, args),
                    [self.limit_stmt(s) for s in body],
                    decorator_list,
                    returns,
                )
            case _:
                raise Exception(
                    f"limit_stmt: unexpected {repr(s)}"
                )

    def limit_functions(self, p: Module) -> Module:
        return Module([
            self.limit_stmt(s) for s in p.body
        ])

    ############################################################################
    # Expose Allocations
    ############################################################################

    def ea_exp(self, e: expr) -> expr:
        match e:
            case Constant() | Name() | FunRef():
                return e
            case Call(func, args):
                return Call(
                    self.ea_exp(func), [self.ea_exp(arg) for arg in args]
                )
            case UnaryOp(op, operand):
                return UnaryOp(op, self.ea_exp(operand))
            case BinOp(left, op, right):
                return BinOp(self.ea_exp(left), op, self.ea_exp(right))
            case BoolOp(op, values):
                return BoolOp(op, [self.ea_exp(value) for value in values])
            case Compare(left, ops, comparators):
                return Compare(self.ea_exp(left), ops, [
                    self.ea_exp(comparator) for comparator in comparators
                ])
            case IfExp(test, body, orelse):
                return IfExp(
                    self.ea_exp(test),
                    self.ea_exp(body),
                    self.ea_exp(orelse),
                )
            case Tuple(elts, Load()):
                length = len(elts)
                size = length * 8 + 8
                tmps = [
                    (Name(generate_name('init')), self.ea_exp(elt))
                    for elt in elts
                ]
                result = Name(generate_name('alloc'))
                return Begin([
                    *[Assign([tmp], e) for tmp, e in tmps],
                    If(
                        Compare(
                            BinOp(
                                GlobalValue('free_ptr'), Add(), Constant(size)
                            ),
                            [Lt()],
                            [GlobalValue('fromspace_end')],
                        ),
                        [Expr(Constant(0))],
                        [Collect(size)],
                    ),
                    Assign([result], Allocate(length, typeof(e))),
                    *[
                        Assign([Subscript(result, Constant(i), Store())], tmp)
                        for i, (tmp, _) in enumerate(tmps)
                    ],
                ], result)
            case List(elts, Load()):
                length = len(elts)
                size = length * 8 + 8
                tmps = [
                    (Name(generate_name('init')), self.ea_exp(elt))
                    for elt in elts
                ]
                result = Name(generate_name('alloc'))
                return Begin([
                    *[Assign([tmp], e) for tmp, e in tmps],
                    If(
                        Compare(
                            BinOp(
                                GlobalValue('free_ptr'), Add(), Constant(size)
                            ),
                            [Lt()],
                            [GlobalValue('fromspace_end')],
                        ),
                        [Expr(Constant(0))],
                        [Collect(size)],
                    ),
                    Assign([result], AllocateArray(length, typeof(e))),
                    *[
                        Expr(Call(
                            Name('array_store'), [result, Constant(i), tmp]
                        ))
                        for i, (tmp, _) in enumerate(tmps)
                    ],
                ], result)
            case Subscript(value, slice, ctx):
                return Subscript(self.ea_exp(value), self.ea_exp(slice), ctx)
            case Begin(body, result):
                return Begin(
                    [self.ea_stmt(s) for s in body], self.ea_exp(result)
                )
            case _:
                raise Exception(
                    f"ea_exp: unexpected {repr(e)}"
                )

    def ea_stmt(self, s: stmt) -> stmt:
        match s:
            case Expr(value):
                return Expr(self.ea_exp(value))
            case Assign(targets, value):
                return Assign(targets, self.ea_exp(value))
            case If(test, body, orelse):
                return If(
                    self.ea_exp(test),
                    [self.ea_stmt(s) for s in body],
                    [self.ea_stmt(s) for s in orelse],
                )
            case While(test, body, orelse):
                return While(
                    self.ea_exp(test),
                    [self.ea_stmt(s) for s in body],
                    [self.ea_stmt(s) for s in orelse],
                )
            case Return(value):
                return s if value is None else Return(self.ea_exp(value))
            case FunctionDef(name, args, body, decorator_list, returns):
                return FunctionDef(
                    name,
                    args,
                    [self.ea_stmt(s) for s in body],
                    decorator_list,
                    returns,
                )
            case _:
                raise Exception(
                    f"ea_stmt: unexpected {repr(s)}"
                )

    def expose_allocation(self, p: Module) -> Module:
        return Module([
            self.ea_stmt(s) for s in p.body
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

    def tmps_to_stmts(self, tmps: Temporaries) -> list[stmt]:
        return [Assign([tmp], e) for tmp, e in tmps]

    def rco_exp(self, e: expr, need_atomic: bool) -> tuple[expr, Temporaries]:
        match e:
            case Constant() | Name() | GlobalValue():
                return e, []
            case Allocate() | AllocateArray() | FunRef():
                return self.rco_atom(e, [], need_atomic)
            case Call(func, args):
                func, tmps_body = self.rco_exp(func, True)
                args = []
                for arg in e.args:
                    arg, tmps_arg = self.rco_exp(arg, True)
                    args.append(arg)
                    tmps_body += tmps_arg
                return self.rco_atom(Call(func, args), tmps_body, need_atomic)
            case UnaryOp(op, operand):
                operand, tmps_body = self.rco_exp(operand, True)
                return self.rco_atom(
                    UnaryOp(op, operand), tmps_body, need_atomic
                )
            case BinOp(left, op, right):
                left, tmps_left = self.rco_exp(left, True)
                right, tmps_right = self.rco_exp(right, True)
                return self.rco_atom(
                    BinOp(left, op, right),
                    tmps_left + tmps_right,
                    need_atomic,
                )
            case Compare(left, [op], [right]):
                left, tmps_left = self.rco_exp(left, True)
                right, tmps_right = self.rco_exp(right, True)
                return self.rco_atom(
                    Compare(left, [op], [right]),
                    tmps_left + tmps_right,
                    need_atomic,
                )
            case IfExp(test, body, orelse):
                test, tmps = self.rco_pred(test)
                body, tmps_body = self.rco_exp(body, need_atomic)
                body = Begin(
                    self.tmps_to_stmts(tmps_body), body
                )
                orelse, tmps_orelse = self.rco_exp(orelse, need_atomic)
                orelse = Begin(
                    self.tmps_to_stmts(tmps_orelse), orelse
                )
                return self.rco_atom(
                    IfExp(test, body, orelse), tmps, need_atomic
                )
            case Subscript(value, slice, ctx):
                value, tmps_value = self.rco_exp(value, True)
                slice, tmps_slice = self.rco_exp(slice, True)
                return self.rco_atom(
                    Subscript(value, slice, ctx),
                    tmps_value + tmps_slice,
                    need_atomic,
                )
            case Begin(body, result):
                body = [s for s in body for s in self.rco_stmt(s)]
                result, tmps = self.rco_exp(result, False)
                body += self.tmps_to_stmts(tmps)
                if need_atomic:
                    tmp = Name(generate_name('tmp'))
                    return tmp, [(tmp, Begin(body, result))]
                return Begin(body, result), []
            case _:
                raise Exception(
                    f"rco_exp: unexpected {repr(e)}"
                )

    def rco_pred(self, test: expr) -> tuple[expr, Temporaries]:
        test, tmps = self.rco_exp(test, False)
        if not isinstance(test, (Compare, IfExp, Begin)):
            test, tmps = self.rco_atom(test, tmps, True)
        return test, tmps

    def rco_stmt(self, s: stmt) -> list[stmt]:
        match s:
            case Expr(value):
                value, tmps = self.rco_exp(value, False)
                return [
                    *self.tmps_to_stmts(tmps),
                    Expr(value),
                ]
            case Assign(targets, value):
                value, tmps = self.rco_exp(value, False)
                return [
                    *self.tmps_to_stmts(tmps),
                    Assign(targets, value),
                ]
            case If(test, body, orelse):
                test, tmps = self.rco_pred(test)
                return [If(
                    Begin(self.tmps_to_stmts(tmps), test),
                    [s for s in body for s in self.rco_stmt(s)],
                    [s for s in orelse for s in self.rco_stmt(s)],
                )]
            case While(test, body, orelse):
                test, tmps = self.rco_pred(test)
                return [While(
                    Begin(self.tmps_to_stmts(tmps), test),
                    [s for s in body for s in self.rco_stmt(s)],
                    [s for s in orelse for s in self.rco_stmt(s)],
                )]
            case Collect():
                return [s]
            case Return(value):
                if value is None:
                    value = Constant(0)
                value, tmps = self.rco_exp(value, False)
                return [
                    *self.tmps_to_stmts(tmps),
                    Return(value),
                ]
            case FunctionDef(name, args, body, decorator_list, returns):
                return [FunctionDef(
                    name,
                    args,
                    [s for s in body for s in self.rco_stmt(s)],
                    decorator_list,
                    returns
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
        basic_blocks: dict[str, list[stmt]],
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
        basic_blocks: dict[str, list[stmt]],
    ) -> Promise[list[stmt]]:
        match e:
            case Call() | Allocate() | AllocateArray():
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
                    basic_blocks,
                )
            case _:
                return cont

    def explicate_assign(
        self,
        value: expr,
        target: expr,
        cont: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]],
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
                    basic_blocks,
                )
            case _:
                return Promise(lambda: [Assign([target], value), *cont.force()])

    def explicate_pred(
        self,
        test: expr,
        body: Promise[list[stmt]],
        orelse: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]],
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
                    basic_blocks,
                )
            case _:
                return Promise(lambda: [If(
                    Compare(test, [NotEq()], [Constant(False)]),
                    self.create_block(body, basic_blocks).force(),
                    self.create_block(orelse, basic_blocks).force(),
                )])

    def explicate_tail(
        self,
        value: expr,
        basic_blocks: dict[str, list[stmt]],
    ) -> Promise[list[stmt]]:
        match value:
            case Call(func, args):
                return Promise(lambda: [TailCall(func, args)])
            case IfExp(test, body, orelse):
                body = self.explicate_tail(body, basic_blocks)
                orelse = self.explicate_tail(orelse, basic_blocks)
                return self.explicate_pred(test, body, orelse, basic_blocks)
            case Begin(body, result):
                return self.explicate_stmts(
                    body,
                    self.explicate_tail(result, basic_blocks),
                    basic_blocks,
                )
            case _:
                return Promise(lambda: [Return(value)])

    def explicate_stmt(
        self,
        s: stmt,
        cont: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]],
    ) -> Promise[list[stmt]]:
        match s:
            case Expr(value):
                return self.explicate_effect(value, cont, basic_blocks)
            case Assign([target], value):
                return self.explicate_assign(value, target, cont, basic_blocks)
            case Return(value):
                if value is None:
                    value = Constant(0)
                return self.explicate_tail(value, basic_blocks)
            case If(test, body, orelse):
                goto = self.create_block(cont, basic_blocks)
                return self.explicate_pred(
                    test,
                    self.explicate_stmts(body, goto, basic_blocks),
                    self.explicate_stmts(orelse, goto, basic_blocks),
                    basic_blocks,
                )
            case While(test, body, orelse):
                label = label_name(generate_name('block'))
                start = Promise[list[stmt]](lambda: [Goto(label)])
                goto = self.create_block(cont, basic_blocks)
                basic_blocks[label] = self.explicate_pred(
                    test,
                    self.explicate_stmts(body, start, basic_blocks),
                    self.explicate_stmts(orelse, goto, basic_blocks),
                    basic_blocks,
                ).force()
                return start
            case Collect():
                return Promise(lambda: [s, *cont.force()])
            case Return(value):
                if value is None:
                    value = Constant(0)
                return self.explicate_tail(value, basic_blocks)
            case _:
                raise Exception(
                    f"explicate_stmt: unexpected {repr(s)}"
                )

    def explicate_stmts(
        self,
        ss: list[stmt],
        cont: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]],
    ) -> Promise[list[stmt]]:
        body = cont
        for s in reversed(ss):
            body = self.explicate_stmt(s, body, basic_blocks)
        return body

    def explicate_function(self, f: FunctionDef) -> CFunctionDef:
        basic_blocks = {}
        basic_blocks[label_name(f'{f.name}_start')] = self.explicate_stmts(
            f.body, Promise(lambda: [Return(Constant(0))]), basic_blocks
        ).force()
        return CFunctionDef(
            f.name,
            cast(Any, f.args),
            basic_blocks,
            cast(Any, f.returns)
        )

    def explicate_control(self, p: Module) -> CProgramDefs:
        return CProgramDefs([
            self.explicate_function(f)
            for f in p.body if isinstance(f, FunctionDef)
        ])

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
            case GlobalValue(id):
                return Global(id)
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
            case Mult():
                return 'imulq'
            case _:
                raise Exception(
                    f"select_op: unexpected {repr(op)}"
                )

    def select_cmp(self, op: cmpop) -> str:
        match op:
            case Eq() | Is():
                return 'e'
            case NotEq() | IsNot():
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

    def select_call(self, id: str, args: list[expr]) -> list[instr]:
        BUILTIN_FUNCTIONS = {
            'input_int': 'read_int',
            'print': 'print_int',
            'exit': 'exit',
        }
        if id == 'exit' and len(args) == 0:
            args = [Constant(255)]
        match id, args:
            case 'len', [arg]:
                MASK = ((1 << 6) - 1) << 1
                return [
                    Instr('movq', [self.select_arg(arg), Reg('r11')]),
                    Instr('movq', [Deref('r11', 0), Reg('rax')]),
                    Instr('andq', [Immediate(MASK), Reg('rax')]),
                    Instr('sarq', [Immediate(1), Reg('rax')]),
                ]
            case 'array_len', [arg]:
                MASK = ((1 << 60) - 1) << 2
                return [
                    Instr('movq', [self.select_arg(arg), Reg('r11')]),
                    Instr('movq', [Deref('r11', 0), Reg('rax')]),
                    Instr('movq', [Immediate(MASK), Reg('rcx')]),
                    Instr('andq', [Reg('rcx'), Reg('rax')]),
                    Instr('sarq', [Immediate(2), Reg('rax')]),
                ]
            case 'array_load', [value, Constant(int(slice))]:
                return [
                    Instr('movq', [self.select_arg(value), Reg('r11')]),
                    Instr('movq', [Deref('r11', 8 * slice + 8), Reg('rax')]),
                ]
            case 'array_load', [value, slice]:
                return [
                    Instr('movq', [self.select_arg(slice), Reg('r11')]),
                    Instr('salq', [Immediate(3), Reg('r11')]),
                    Instr('addq', [self.select_arg(value), Reg('r11')]),
                    Instr('movq', [Deref('r11', 8), Reg('rax')]),
                ]
            case 'array_store', [target, Constant(int(slice)), value]:
                return [
                    Instr('movq', [self.select_arg(target), Reg('r11')]),
                    Instr('movq', [
                        self.select_arg(value), Deref('r11', 8 * slice + 8)
                    ]),
                ]
            case 'array_store', [target, slice, value]:
                return [
                    Instr('movq', [self.select_arg(slice), Reg('r11')]),
                    Instr('salq', [Immediate(3), Reg('r11')]),
                    Instr('addq', [self.select_arg(target), Reg('r11')]),
                    Instr('movq', [self.select_arg(value), Deref('r11', 8)]),
                ]
            case _ if id in BUILTIN_FUNCTIONS:
                func = BUILTIN_FUNCTIONS[id]
                return [
                    *[
                        Instr('movq', [self.select_arg(arg), Reg(id)])
                        for arg, id in zip(args, PARAM_REGS)
                    ],
                    Callq(func, len(args)),
                ]
            case _:
                return [
                    *[
                        Instr('movq', [self.select_arg(arg), Reg(id)])
                        for arg, id in zip(args, PARAM_REGS)
                    ],
                    IndirectCallq(Variable(id), len(args)),
                ]

    def select_exp(self, e: expr) -> list[instr]:
        match e:
            case Constant() | Name() | GlobalValue():
                return [
                    Instr('movq', [self.select_arg(e), Reg('rax')])
                ]
            case Call(Name(id), args):
                return self.select_call(id, args)
            case UnaryOp(USub(), operand):
                return [
                    Instr('movq', [self.select_arg(operand), Reg('rax')]),
                    Instr('negq', [Reg('rax')]),
                ]
            case UnaryOp(Not(), operand):
                return [
                    Instr('movq', [self.select_arg(operand), Reg('rax')]),
                    Instr('xorq', [Immediate(1), Reg('rax')]),
                ]
            case BinOp(left, op, right):
                return [
                    Instr('movq', [self.select_arg(left), Reg('rax')]),
                    Instr(
                        self.select_op(op),
                        [self.select_arg(right), Reg('rax')],
                    ),
                ]
            case Compare(left, [op], [right]):
                return [
                    Instr(
                        'cmpq',
                        [self.select_arg(right), self.select_arg(left)]
                    ),
                    Instr('set' + self.select_cmp(op), [ByteReg('al')]),
                    Instr('movzbq', [ByteReg('al'), Reg('rax')]),
                ]
            case Subscript(value, Constant(int(slice)), Load()):
                return [
                    Instr('movq', [self.select_arg(value), Reg('r11')]),
                    Instr('movq', [Deref('r11', 8 * slice + 8), Reg('rax')]),
                ]
            case Allocate(length, TupleType(types)):
                size = length * 8 + 8
                tag = 0
                for ty in types:
                    tag = (tag << 1) | int(
                        not isinstance(ty, (IntType, BoolType, VoidType))
                    )
                tag = (tag << 6) | length
                tag = (tag << 1) | 1
                return [
                    Instr('movq', [Global('free_ptr'), Reg('r11')]),
                    Instr('addq', [Immediate(size), Global('free_ptr')]),
                    Instr('movq', [Immediate(tag), Deref('r11', 0)]),
                    Instr('movq', [Reg('r11'), Reg('rax')]),
                ]
            case AllocateArray(length, ty):
                size = length * 8 + 8
                tag = 1
                tag = (tag << 60) | length
                tag = (tag << 1) | int(
                    not isinstance(ty, (IntType, BoolType, VoidType))
                )
                tag = (tag << 1) | 1
                return [
                    Instr('movq', [Global('free_ptr'), Reg('r11')]),
                    Instr('addq', [Immediate(size), Global('free_ptr')]),
                    Instr('movq', [Immediate(tag), Deref('r11', 0)]),
                    Instr('movq', [Reg('r11'), Reg('rax')]),
                ]
            case FunRef(name):
                return [
                    Instr('leaq', [Global(name), Reg('rax')])
                ]
            case _:
                raise Exception(
                    f"select_exp: unexpected {repr(e)}"
                )

    def select_assign(self, id: str, value: expr) -> list[instr]:
        match value:
            case UnaryOp(Not(), Name(id_src)) if id_src == id:
                return [Instr('xorq', [Immediate(1), Variable(id)])]
            case (
                BinOp(Name(id_src), op, e) |
                BinOp(e, Add() as op, Name(id_src))
            ) if id_src == id:
                return [Instr(
                    self.select_op(op), [self.select_arg(e), Variable(id)]
                )]
            case _:
                instrs = self.select_exp(value)
                match instrs[-1]:
                    case (
                        Instr(name, [arg, Reg('rax')])
                    ) if name.startswith('mov') or name == 'leaq':
                        instrs[-1] = Instr(name, [arg, Variable(id)])
                    case _:
                        instrs.append(
                            Instr('movq', [Reg('rax'), Variable(id)])
                        )
                return instrs

    def select_stmt(self, s: stmt, name: str) -> list[instr]:
        match s:
            case Expr(value):
                return self.select_exp(value)
            case Assign([Name(id)], value):
                return self.select_assign(id, value)
            case Assign(
                [Subscript(target, Constant(int(slice)), Store())], value
            ):
                return [
                    *self.select_exp(value),
                    Instr('movq', [self.select_arg(target), Reg('r11')]),
                    Instr('movq', [Reg('rax'), Deref('r11', 8 * slice + 8)]),
                ]
            case Return(value):
                return [
                    *self.select_exp(Constant(0) if value is None else value),
                    Jump(label_name(f'{name}_conclusion')),
                ]
            case Goto(label):
                return [Jump(label)]
            case If(Compare(left, [op], [right]), [Goto(body)], [Goto(orelse)]):
                return [
                    Instr(
                        'cmpq', [self.select_arg(right), self.select_arg(left)]
                    ),
                    JumpIf(self.select_cmp(op), body),
                    Jump(orelse),
                ]
            case Collect(size):
                return [
                    Instr('movq', [Reg('r15'), Reg('rdi')]),
                    Instr('movq', [Immediate(size), Reg('rsi')]),
                    Callq('collect', 2),
                ]
            case TailCall(Name(id), args):
                instrs = self.select_call(id, args)
                match instrs[-1]:
                    case IndirectCallq(func, num_args):
                        instrs[-1] = TailJump(func, num_args)
                    case _:
                        instrs.append(Jump(label_name(f'{name}_conclusion')))
                return instrs
            case _:
                raise Exception(
                    f"select_stmt: unexpected {repr(s)}"
                )

    def select_block(self, ss: list[stmt], name: str) -> list[instr]:
        return [i for s in ss for i in self.select_stmt(s, name)]

    def select_function(self, f: CFunctionDef) -> X86FunctionDef:
        body = {
            l: self.select_block(ss, f.name)
            for l, ss in f.body.items()
        }
        start = label_name(f'{f.name}_start')
        body[start] = [
            Instr('movq', [Reg(id), Variable(arg)])
            for (arg, _), id in zip(f.args, PARAM_REGS)
        ] + body[start]
        return X86FunctionDef(f.name, body, f.var_types)

    def select_instructions(self, p: CProgramDefs) -> X86ProgramDefs:
        return X86ProgramDefs([
            self.select_function(f)
            for f in p.defs if isinstance(f, CFunctionDef)
        ])

    ############################################################################
    # Constant Propagation
    ############################################################################

    def cp_arg(
        self, a: x86_ast.arg, const: dict[location, Optional[Immediate]]
    ) -> x86_ast.arg:
        match a:
            case Reg() | Variable() if a in const:
                imm = const[a]
                return imm if imm is not None else a
            case _:
                return a

    def cp_instr_arith_src(
        self,
        instr: str,
        args: tuple[x86_ast.arg, ...],
        const: dict[location, Optional[Immediate]],
    ) -> tuple[x86_ast.arg, ...]:
        src = tuple([self.cp_arg(arg, const) for arg in args])
        match instr:
            case 'movq':
                return src[0],
            case 'movzbq':
                assert isinstance(src[0], ByteReg)
                return bytereg_to_reg(src[0]),
            case 'leaq':
                return ()
            case instr if instr.startswith('set'):
                return self.cp_arg(Reg('rflags'), const),
            case _:
                return src

    def cp_instr_arith_dst(
        self,
        instr: str,
        args: tuple[x86_ast.arg, ...],
    ) -> x86_ast.arg:
        match instr:
            case 'cmpq':
                return Reg('rflags')
            case instr if instr.startswith('set'):
                assert isinstance(args[-1], ByteReg)
                return bytereg_to_reg(args[-1])
            case _:
                return args[-1]

    def cp_instr_arith(
        self,
        instr: str,
        args: tuple[x86_ast.arg, ...],
        const: dict[location, Optional[Immediate]],
    ) -> Optional[Instr]:
        if instr == 'retq':
            return Instr(instr, args)
        src = self.cp_instr_arith_src(instr, args, const)
        dst = self.cp_instr_arith_dst(instr, args)
        if instr != 'pushq' and isinstance(dst, location):
            const[dst] = None
        match instr:
            case 'movq':
                src0, = src
                if isinstance(src0, Immediate):
                    imm = src0
                    if isinstance(dst, location):
                        const[dst] = imm
                    return Instr('movq', [imm, dst])
            case 'movzbq':
                src0, = src
                if isinstance(src0, Immediate):
                    imm = src0
                    if isinstance(dst, location):
                        const[dst] = imm
                    return Instr('movq', [imm, dst])
            case 'addq':
                src0, src1 = src
                if isinstance(src0, Immediate):
                    if isinstance(src1, Immediate):
                        imm = Immediate(src1.value + src0.value)
                        if isinstance(dst, location):
                            const[dst] = imm
                        return Instr('movq', [imm, dst])
                    elif src0.value == 0:
                        return None
            case 'subq':
                src0, src1 = src
                if isinstance(src0, Immediate):
                    if isinstance(src1, Immediate):
                        imm = Immediate(src1.value - src0.value)
                        if isinstance(dst, location):
                            const[dst] = imm
                        return Instr('movq', [imm, dst])
                    elif src0.value == 0:
                        return None
            case 'xorq':
                src0, src1 = src
                if isinstance(src0, Immediate):
                    if isinstance(src1, Immediate):
                        imm = Immediate(src1.value ^ src0.value)
                        if isinstance(dst, location):
                            const[dst] = imm
                        return Instr('movq', [imm, dst])
                    elif src0.value == 0:
                        return None
            case 'andq':
                src0, src1 = src
                if isinstance(src0, Immediate):
                    if isinstance(src1, Immediate):
                        imm = Immediate(src1.value & src0.value)
                        if isinstance(dst, location):
                            const[dst] = imm
                        return Instr('movq', [imm, dst])
                    elif src0.value == 0:
                        imm = Immediate(0)
                        if isinstance(dst, location):
                            const[dst] = imm
                        return Instr('movq', [imm, dst])
            case 'imulq':
                src0, src1 = src
                if isinstance(src0, Immediate):
                    if isinstance(src1, Immediate):
                        imm = Immediate(src1.value * src0.value)
                        if isinstance(dst, location):
                            const[dst] = imm
                        return Instr('movq', [imm, dst])
                    elif src0.value == 0:
                        imm = Immediate(0)
                        if isinstance(dst, location):
                            const[dst] = imm
                        return Instr('movq', [imm, dst])
                    elif src0.value == 1:
                        return None
                    elif src0.value == -1:
                        return Instr('negq', [dst])
            case 'salq':
                src0, src1 = src
                if isinstance(src0, Immediate):
                    if isinstance(src1, Immediate):
                        imm = Immediate(
                            (src1.value << src0.value) & ((1 << 64) - 1)
                        )
                        if isinstance(dst, location):
                            const[dst] = imm
                        return Instr('movq', [imm, dst])
                    elif src0.value == 0:
                        return None
            case 'sarq':
                src0, src1 = src
                if isinstance(src0, Immediate):
                    if isinstance(src1, Immediate):
                        imm = Immediate(
                            (src1.value >> src0.value) & ((1 << 64) - 1)
                        )
                        if isinstance(dst, location):
                            const[dst] = imm
                        return Instr('movq', [imm, dst])
                    elif src0.value == 0:
                        return None
            case 'negq':
                src0, = src
                if isinstance(src0, Immediate):
                    imm = Immediate(-src0.value)
                    if isinstance(dst, location):
                        const[dst] = imm
                    return Instr('movq', [imm, dst])
            case 'cmpq':
                src0, src1 = src
                if isinstance(src0, Immediate) and isinstance(src1, Immediate):
                    assert isinstance(dst, location)
                    const[dst] = Immediate(int(src1.value) - int(src0.value))
                    return None
                return Instr(instr, [src0, src1])
            case instr if instr.startswith('set'):
                cc = instr[3:]
                src0, = src
                if isinstance(src0, Immediate):
                    imm = Immediate(CC_TO_CMP[cc](src0.value, 0))
                    assert isinstance(dst, location)
                    const[dst] = imm
                    return Instr('movq', [imm, dst])
            case 'pushq':
                return Instr(instr, [src[0]])
        return Instr(instr, args)

    def cp_instr(
        self, i: instr, const: dict[location, Optional[Immediate]]
    ) -> Optional[instr]:
        match i:
            case Instr(instr, args):
                return self.cp_instr_arith(instr, args, const)
            case Callq() | IndirectCallq() | TailJump():
                for id in CALLER_SAVED_REGS:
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

    def cp_function(self, f: X86FunctionDef) -> X86FunctionDef:
        g = DirectedAdjList[str]()
        for l, instrs in f.body.items():
            g.add_vertex(l)
            for i in instrs:
                match i:
                    case Jump(k) | JumpIf(_, k): g.add_edge(l, k)

        def transfer(
            l: str,
            const: dict[location, Optional[Immediate]],
            consts: dict[str, dict[location, Optional[Immediate]]],
        ) -> dict[location, Optional[Immediate]]:
            if l not in f.body:
                return const
            self.cp_block(f.body[l], const)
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
        f.body = {
            l: self.cp_block(instrs, consts[l])
            for l, instrs in f.body.items()
        }
        return f

    def constant_propagation(self, p: X86ProgramDefs) -> X86ProgramDefs:
        return X86ProgramDefs([
            self.cp_function(cast(X86FunctionDef, f))
            for f in p.defs
        ])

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
                    Reg(id) for id in PARAM_REGS[:num_args]
                }
            case IndirectCallq(func, num_args) | TailJump(func, num_args):
                return {
                    Reg(id) for id in PARAM_REGS[:num_args]
                } | ({func} if isinstance(func, location) else set[location]())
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
            case Callq(_, _) | IndirectCallq(_, _):
                return {
                    Reg(id) for id in CALLER_SAVED_REGS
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
        self, body: dict[str, list[instr]]
    ) -> list[tuple[instr, set[location]]]:
        g = DirectedAdjList[str]()
        for l, instrs in body.items():
            g.add_vertex(l)
            for i in instrs:
                match i:
                    case Jump(k) | JumpIf(_, k): g.add_edge(k, l)

        def transfer(
            l: str,
            after: set[location],
            afters: dict[str, list[tuple[instr, set[location]]]]
        ) -> set[location]:
            assert isinstance(body, dict)
            if l not in body:
                return after
            before, afters[l] = self.uncover_live_block(body[l], after)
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
        self, i: instr, after: set[location], var_types: dict[str, Type]
    ) -> set[tuple[location, location]]:
        match i:
            case Instr('movq', [src, _]) if isinstance(src, location):
                return {
                    (d, v)
                    for d in self.uncover_write(i) for v in after
                    if v != d and v != src
                }
            case Instr('movzbq', [ByteReg(id), _]):
                src = bytereg_to_reg(ByteReg(id))
                return {
                    (d, v)
                    for d in self.uncover_write(i) for v in after
                    if v != d and v != src
                }
            case Callq('collect', _) | IndirectCallq(_, _):
                return {
                    (d, v)
                    for d in self.uncover_write(i) for v in after
                    if v != d
                } | {
                    (Reg(id), v)
                    for id in CALLEE_SAVED_REGS for v in after
                    if isinstance(v, Variable)
                    if isinstance(var_types[v.id], ROOT_TYPES)
                }
            case _:
                return {
                    (d, v)
                    for d in self.uncover_write(i) for v in after
                    if v != d
                }

    def build_interference(
        self,
        instrs: list[tuple[instr, set[location]]],
        var_types: dict[str, Type],
    ) -> UndirectedAdjList[location]:
        g = UndirectedAdjList[location]()
        for i, after in instrs:
            for u, v in self.build_interference_instr(i, after, var_types):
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
            vpos: KeyWithPosition[Variable],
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
        self,
        instrs: list[tuple[instr, set[location]]],
        var_types: dict[str, Type],
    ) -> dict[Variable, x86_ast.arg]:
        REG = [
            'rcx', 'rdx', 'rsi', 'rdi', 'r8', 'r9',
            'r10', 'rbx', 'r12', 'r13', 'r14'
        ]
        N = len(REG)
        g = self.build_interference(instrs, var_types)
        m = self.build_move(instrs)
        vars = {
            a
            for i, _ in instrs if isinstance(i, Instr)
            for a in i.args if isinstance(a, Variable)
        }
        color = self.color_graph(g, m, vars)
        home = {}
        stack = {}
        root = {}
        for v, c in color.items():
            if c < N:
                home[v] = Reg(REG[c])
            elif isinstance(var_types[v.id], ROOT_TYPES):
                if c not in root:
                    root[c] = len(root) * 8 + 8
                home[v] = Deref('r15', -root[c])
            else:
                if c not in stack:
                    stack[c] = len(stack) * 8 + 40
                home[v] = Deref('rbp', -stack[c])
        return home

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
        match i:
            case Instr(instr, args):
                return Instr(instr, [
                    self.assign_homes_arg(a, home) for a in args
                ])
            case IndirectCallq(func, num_args):
                return IndirectCallq(
                    self.assign_homes_arg(func, home), num_args
                )
            case TailJump(func, arity):
                return TailJump(
                    self.assign_homes_arg(func, home), arity
                )
            case _:
                return i

    def assign_homes_block(
        self, instrs: list[instr], home: dict[Variable, x86_ast.arg]
    ) -> list[instr]:
        return [self.assign_homes_instr(i, home) for i in instrs]

    def assign_homes_function(self, f: X86FunctionDef) -> X86FunctionDef:
        home = self.allocate_registers(self.uncover_live(f.body), f.var_types)
        used_callee = set[Reg]()
        stack_space = 0
        root_space = 0
        for arg in home.values():
            match arg:
                case Reg(id) if id in CALLEE_SAVED_REGS:
                    used_callee.add(arg)
                case Deref('rbp', offset):
                    stack_space = max(stack_space, -offset - 32)
                case Deref('r15', offset):
                    root_space = max(root_space, -offset)
        f.body = {
            l: self.assign_homes_block(instrs, home)
            for l, instrs in f.body.items()
        }
        f.used_callee = list(used_callee)
        f.stack_space = stack_space
        f.root_space = root_space
        return f

    def assign_homes(self, p: X86ProgramDefs) -> X86ProgramDefs:
        if FLAGS['constant_propagation']:
            p = self.constant_propagation(p)
            print("## constant_propagation\n", file=sys.stderr)
            print(p, file=sys.stderr)
            print("## assign_homes\n", file=sys.stderr)
        return X86ProgramDefs([
            self.assign_homes_function(f)
            for f in p.defs if isinstance(f, X86FunctionDef)
        ])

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
                    Instr('movq', [Reg('rax'), Deref(reg_dst, offset_dst)]),
                ]
            case Instr('movzbq', [src, Deref(reg_dst, offset_dst)]):
                return [
                    Instr('movzbq', [src, Reg('rax')]),
                    Instr('movq', [Reg('rax'), Deref(reg_dst, offset_dst)]),
                ]
            case Instr('leaq', [src, Deref(reg_dst, offset_dst)]):
                return [
                    Instr('leaq', [src, Reg('rax')]),
                    Instr('movq', [Reg('rax'), Deref(reg_dst, offset_dst)]),
                ]
            case Instr('cmpq', [src, Immediate(value)]):
                return [
                    Instr('movq', [Immediate(value), Reg('rax')]),
                    Instr('cmpq', [src, Reg('rax')]),
                ]
            case Instr(instr, [
                Deref(reg_src, offset_src),
                Deref(reg_dst, offset_dst)
            ]):
                return [
                    Instr('movq', [Deref(reg_src, offset_src), Reg('rax')]),
                    Instr(instr, [Reg('rax'), Deref(reg_dst, offset_dst)]),
                ]
            case TailJump(func, arity) if func != Reg('rax'):
                return [
                    Instr('movq', [func, Reg('rax')]),
                    TailJump(Reg('rax'), arity),
                ]
            case _:
                return [i]

    def patch_function(self, f: X86FunctionDef) -> X86FunctionDef:
        f.body = {
            l: [i for i in instrs for i in self.patch_instr(i)]
            for l, instrs in f.body.items()
        }
        return f

    def patch_instructions(self, p: X86ProgramDefs) -> X86ProgramDefs:
        return X86ProgramDefs([
            self.patch_function(f)
            for f in p.defs if isinstance(f, X86FunctionDef)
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
            k, = g.adjacent(l)
            match p.body[k][-1]:
                case Jump(_l) if _l == l:
                    p.body[k] = p.body[k][:-1] + p.body[l]
                    del p.body[l]
        return p

    ############################################################################
    # Prelude & Conclusion
    ############################################################################

    def prelude_and_conclusion_function(
        self, f: X86FunctionDef
    ) -> X86FunctionDef:
        offset = (
            f.stack_space + f.stack_space % 16
            if f.stack_space != 0 else
            len(f.used_callee) % 2 * 8
        )
        prelude_stack = [
            Instr('pushq', [Reg('rbp')]),
            Instr('movq', [Reg('rsp'), Reg('rbp')]),
            *[Instr('pushq', [a]) for a in f.used_callee],
            Instr('subq', [Immediate(offset), Reg('rsp')]),
        ]
        prelude_root = [
            *[
                Instr('movq', [Immediate(0), Deref('r15', i)])
                for i in range(0, f.root_space, 8)
            ],
            Instr('addq', [Immediate(f.root_space), Reg('r15')])
        ]
        conclusion = [
            Instr('subq', [Immediate(f.root_space), Reg('r15')]),
            Instr('addq', [Immediate(offset), Reg('rsp')]),
            *[
                Instr('popq', [a])
                for a in reversed([Reg('rbp')] + f.used_callee)
            ],
        ]
        for l, instrs in f.body.items():
            match instrs[-1]:
                case TailJump(Reg('rax')):
                    f.body[l] = [
                        *instrs[:-1],
                        *conclusion,
                        IndirectJump(Reg('rax')),
                    ]
        if f.name == 'main':
            f.body[label_name('main')] = [
                *prelude_stack,
                Instr('movq', [Immediate(65536), Reg('rdi')]),
                Instr('movq', [Immediate(65536), Reg('rsi')]),
                Callq('initialize', 2),
                Instr('movq', [Global('rootstack_begin'), Reg('r15')]),
                *prelude_root,
                Jump(label_name('main_start')),
            ]
        else:
            f.body[label_name(f.name)] = [
                *prelude_stack,
                *prelude_root,
                Jump(label_name(f'{f.name}_start')),
            ]
        f.body[label_name(f'{f.name}_conclusion')] = [
            *conclusion,
            Instr('retq', []),
        ]
        return f

    def prelude_and_conclusion(self, p: X86ProgramDefs) -> X86Program:
        p_ = X86Program(dict(
            item
            for f in p.defs if isinstance(f, X86FunctionDef)
            for item in self.prelude_and_conclusion_function(f).body.items()
        ))
        if FLAGS['remove_jumps']:
            print("## prelude_and_conclusion\n", file=sys.stderr)
            print(p_, file=sys.stderr)
            p_ = self.remove_jumps(p_)
            print("## remove_jumps\n", file=sys.stderr)
            print(p_, file=sys.stderr)
        return p_
