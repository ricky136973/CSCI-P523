import ast
from ast import *
from utils import generate_name
import x86_ast
from x86_ast import *
import os
from typing import List, Tuple, Set, Dict, Sequence

Binding = Tuple[Name, expr]
Temporaries = List[Binding]


class Compiler:

    ############################################################################
    # Partial Eval
    ############################################################################

    def pe_neg(self, operand: expr) -> expr:
        match operand:
            case Constant(int(value)):
                return Constant(-value)
            case BinOp(Constant(int(value)), Add(), e):
                return BinOp(Constant(-value), Add(), self.pe_neg(e))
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

    def pe_exp(self, e: expr, const: dict[str, expr]) -> expr:
        match e:
            case Name(id):
                return const[id] if id in const else e
            case UnaryOp(USub(), operand):
                return self.pe_neg(self.pe_exp(operand, const))
            case BinOp(left, Add(), right):
                return self.pe_add(
                    self.pe_exp(left, const),
                    self.pe_exp(right, const)
                )
            case BinOp(left, Sub(), right):
                return self.pe_add(
                    self.pe_exp(left, const),
                    self.pe_neg(self.pe_exp(right, const))
                )
            case _:
                return e

    def pe_stmt(self, s: stmt, const: dict[str, expr]) -> stmt:
        match s:
            case Expr(Call(Name('print'), [arg])):
                return Expr(Call(Name('print'), [self.pe_exp(arg, const)]))
            case Expr(value):
                return Expr(self.pe_exp(value, const))
            case Assign([Name(id)], value):
                value = self.pe_exp(value, const)
                if isinstance(value, Constant):
                    const[id] = value
                elif id in const:
                    del const[id]
                return Assign([Name(id)], value)
            case _:
                raise NotImplementedError(
                    f"pe_stmt not implemented for {type(s)}"
                )

    def partial_eval(self, p: Module) -> Module:
        const = {}
        return Module([
            self.pe_stmt(s, const) for s in p.body
        ])

    ############################################################################
    # Remove Complex Operands
    ############################################################################

    def rco_exp(self, e: expr, need_atomic: bool) -> tuple[expr, Temporaries]:
        match e:
            case Constant() | Name():
                return e, []
            case Call(Name('input_int'), []):
                if need_atomic:
                    tmp = Name(generate_name('tmp'))
                    return tmp, [(tmp, e)]
                else:
                    return e, []
            case UnaryOp(op, operand):
                operand, tmps = self.rco_exp(operand, True)
                e = UnaryOp(op, operand)
                if need_atomic:
                    tmp = Name(generate_name('tmp'))
                    return tmp, tmps + [(tmp, e)]
                else:
                    return e, tmps
            case BinOp(left, op, right):
                left, tmps_left = self.rco_exp(left, True)
                right, tmps_right = self.rco_exp(right, True)
                e = BinOp(left, op, right)
                tmps = tmps_left + tmps_right
                if need_atomic:
                    tmp = Name(generate_name('tmp'))
                    return tmp, tmps + [(tmp, e)]
                else:
                    return e, tmps
            case _:
                raise NotImplementedError(
                    f"rco_exp not implemented for {type(e)}"
                )

    def rco_stmt(self, s: stmt) -> Sequence[stmt]:
        match s:
            case Expr(Call(Name('print'), [arg])):
                arg, tmps = self.rco_exp(arg, True)
                return [Assign([tmp], e) for tmp, e in tmps] + [
                    Expr(Call(Name('print'), [arg]))
                ]
            case Expr(value):
                value, tmps = self.rco_exp(value, False)
                return [Assign([tmp], e) for tmp, e in tmps] + [
                    Expr(value)
                ]
            case Assign([Name(id)], value):
                value, tmps = self.rco_exp(value, False)
                return [Assign([tmp], e) for tmp, e in tmps] + [
                    Assign([Name(id)], value)
                ]
            case _:
                raise NotImplementedError(
                    f"rco_stmt not implemented for {type(s)}"
                )

    def remove_complex_operands(self, p: Module) -> Module:
        return Module([
            s for s in p.body for s in self.rco_stmt(s)
        ])

    ############################################################################
    # Select Instructions
    ############################################################################

    # The expression e passed to select_arg should furthermore be an atom.
    # (But there is no type for atoms, so the type of e is given as expr.)
    def select_arg(self, e: expr) -> x86_ast.arg:
        match e:
            case Constant(int(value)):
                return Immediate(value)
            case Name(id):
                return Variable(id)
            case _:
                raise NotImplementedError(
                    f"select_arg not implemented for {type(e)}"
                )

    def select_op(self, op: operator) -> str:
        match op:
            case Add():
                return 'addq'
            case Sub():
                return 'subq'
            case _:
                raise NotImplementedError(
                    f"select_op not implemented for {type(op)}"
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
            case BinOp(left, op, right):
                return [
                    Instr('movq', [self.select_arg(left), Reg('rax')]),
                    Instr(
                        self.select_op(op),
                        [self.select_arg(right), Reg('rax')]
                    )
                ]
            case _:
                raise NotImplementedError(
                    f"select_exp not implemented for {type(e)}"
                )

    def select_stmt(self, s: stmt) -> list[instr]:
        match s:
            case Expr(Call(Name('print'), [arg])):
                return [
                    Instr('movq', [self.select_arg(arg), Reg('rdi')]),
                    Callq('print_int', 1)
                ]
            case Expr(Call(Name('input_int'), [])):
                return [
                    Callq('read_int', 0)
                ]
            case Expr(value):
                return []
            case Assign([Name(id)], value):
                match value:
                    case Name(id_src) if id_src == id:
                        return []
                    case (
                        BinOp(Name(id_src), op, e) |
                        BinOp(e, Add() as op, Name(id_src))
                    ) if id_src == id:
                        return [Instr(
                            self.select_op(op),
                            [self.select_arg(e), Variable(id)]
                        )]
                    case _:
                        return self.select_exp(value) + [
                            Instr('movq', [Reg('rax'), Variable(id)])
                        ]
            case _:
                raise NotImplementedError(
                    f"select_stmt not implemented for {type(s)}"
                )

    def select_instructions(self, p: Module) -> X86Program:
        return X86Program([
            i for s in p.body for i in self.select_stmt(s)
        ])

    ############################################################################
    # Assign Homes
    ############################################################################

    def assign_homes_arg(
            self, a: x86_ast.arg, home: dict[Variable, x86_ast.arg]
    ) -> x86_ast.arg:
        match a:
            case Variable():
                if not a in home:
                    home[a] = Deref('rbp', -8 * (len(home) + 1))
                return home[a]
            case _:
                return a

    def assign_homes_instr(
            self, i: instr, home: dict[Variable, x86_ast.arg]
    ) -> instr:
        return Instr(i.instr, [
            self.assign_homes_arg(a, home) for a in i.args
        ]) if isinstance(i, Instr) else i

    def assign_homes_instrs(self, instrs: list[instr]) -> list[instr]:
        home = {}
        return [self.assign_homes_instr(i, home) for i in instrs]

    def assign_homes(self, p: X86Program) -> X86Program:
        return X86Program(dict([
            (l, self.assign_homes_instrs(instrs))
            for l, instrs in p.body.items()
        ])) if isinstance(p.body, dict) else X86Program(
            self.assign_homes_instrs(p.body)
        )

    ############################################################################
    # Patch Instructions
    ############################################################################

    def patch_instr(self, i: instr) -> list[instr]:
        match i:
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
    # Prelude & Conclusion
    ############################################################################

    def prelude_and_conclusion_instrs(self, instrs: list[instr]) -> list[instr]:
        offset = 0
        for i in instrs:
            if isinstance(i, Instr):
                for a in i.args:
                    if isinstance(a, Deref) and a.reg == 'rbp':
                        offset = max(offset, -a.offset)
        offset += offset % 16
        return [
            Instr('pushq', [Reg('rbp')]),
            Instr('movq', [Reg('rsp'), Reg('rbp')]),
            Instr('subq', [Immediate(offset), Reg('rsp')]),
            *instrs,
            Instr('addq', [Immediate(offset), Reg('rsp')]),
            Instr('popq', [Reg('rbp')]),
            Instr('retq', [])
        ]

    def prelude_and_conclusion(self, p: X86Program) -> X86Program:
        return X86Program(dict([
            (l, self.prelude_and_conclusion_instrs(instrs))
            for l, instrs in p.body.items()
        ])) if isinstance(p.body, dict) else X86Program(
            self.prelude_and_conclusion_instrs(p.body)
        )
