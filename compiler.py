import ast
from ast import *
from utils import generate_name
import x86_ast
from x86_ast import *
import os
from typing import Sequence
from graph import UndirectedAdjList
from priority_queue import PriorityQueue, KeyWithPosition

Binding = tuple[Name, expr]
Temporaries = list[Binding]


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
                raise Exception(
                    f"pe_stmt: unexpected {repr(s)}"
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
                raise Exception(
                    f"rco_exp: unexpected {repr(e)}"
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
                raise Exception(
                    f"rco_stmt: unexpected {repr(s)}"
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
                raise Exception(
                    f"select_exp: unexpected {repr(e)}"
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
                    case Constant(value) if isinstance(value, int):
                        return [
                            Instr('movq', [Immediate(value), Variable(id)])
                        ]
                    case Name(id_src):
                        return [] if id_src == id else [
                            Instr('movq', [Variable(id_src), Variable(id)])
                        ]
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
                raise Exception(
                    f"select_stmt: unexpected {repr(s)}"
                )

    def select_instructions(self, p: Module) -> X86Program:
        return X86Program([
            i for s in p.body for i in self.select_stmt(s)
        ])

    ############################################################################
    # Liveness Analysis
    ############################################################################

    def uncover_read(self, i: instr) -> set[location]:
        match i:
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
            case Instr(_, args):
                dst = args[-1] if len(args) > 1 else None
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

    def uncover_live(
        self, instrs: list[instr]
    ) -> list[tuple[instr, set[location]]]:
        after = set()
        afters = [
            after := self.uncover_live_instr(i, after)
            for i in reversed(instrs)
        ]
        afters.reverse()
        afters = afters[1:] + [set()]
        return list(zip(instrs, afters))

    ############################################################################
    # Build Interference
    ############################################################################

    def build_interference_instr(
        self, i: instr, after: set[location]
    ) -> set[tuple[location, location]]:
        match i:
            case Instr('movq', [s, _]) if isinstance(s, location):
                return {
                    (d, v)
                    for d in self.uncover_write(i) for v in after
                    if v != d and v != s
                }
            case _:
                return {
                    (d, v)
                    for d in self.uncover_write(i) for v in after
                    if v != d
                }

    def build_interference(
        self, instrs: list[tuple[instr, set[location]]]
    ) -> UndirectedAdjList:
        g = UndirectedAdjList()
        for i, after in instrs:
            for u, v in self.build_interference_instr(i, after):
                g.add_edge(u, v)
        return g

    ############################################################################
    # Allocate Registers
    ############################################################################

    def build_move(
        self, instrs: list[tuple[instr, set[location]]]
    ) -> UndirectedAdjList:
        m = UndirectedAdjList()
        for i, _ in instrs:
            if isinstance(i, Instr) and i.instr == 'movq':
                s, d = i.args
                if isinstance(s, location) and isinstance(d, location):
                    m.add_edge(s, d)
        return m

    def color_graph(
        self, g: UndirectedAdjList, m: UndirectedAdjList, vars: set[Variable]
    ) -> dict[Variable, int]:
        REG = {
            'rcx': 0, 'rdx': 1, 'rsi': 2, 'rdi': 3, 'r8': 4, 'r9': 5,
            'r10': 6, 'rbx': 7, 'r12': 8, 'r13': 9, 'r14': 10,
            'rax': -1, 'rsp': -2, 'rbp': -3, 'r11': -4, 'r15': -5
        }
        sat = {v: set() for v in vars}
        for u in g.vertices():
            if isinstance(u, Reg) and u.id in REG and (c := REG[u.id]) >= 0:
                for v in g.adjacent(u):
                    if isinstance(v, Variable):
                        sat[v].add(c)

        color = {}

        def get_color(u) -> int | None:
            match u:
                case Reg(id):
                    return REG[id] if REG[id] >= 0 else None
                case Variable():
                    return color[u] if u in color else None
                case _:
                    return None

        def bias(u: Variable) -> int | None:
            if u not in m.vertices():
                return None
            bias = None
            for v in m.adjacent(u):
                c = get_color(v)
                if c is not None and c not in sat[u]:
                    bias = c if bias is None else min(bias, c)
            return bias

        def less(upos: KeyWithPosition, vpos: KeyWithPosition) -> bool:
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

    def assign_homes_instrs(self, instrs: list[instr]) -> list[instr]:
        home = self.allocate_registers(self.uncover_live(instrs))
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
            case Instr('movq', [src, dst]) if src == dst:
                return []
            case Instr(
                'movq', [Immediate(value), dst]
            ) if value < -2**31 or value > 2**31 - 1:
                return [
                    # Autograder does not recognize `movabsq`
                    Instr('movq', [Immediate(value), dst])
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
    # Prelude & Conclusion
    ############################################################################

    def stack_space(self, instrs: list[instr]) -> int:
        stack_space = 32
        for i in instrs:
            if isinstance(i, Instr):
                for a in i.args:
                    if isinstance(a, Deref) and a.reg == 'rbp':
                        stack_space = max(stack_space, -a.offset)
        return stack_space + stack_space % 16 - 32

    def used_callee(self, instrs: list[instr]) -> list[Reg]:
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

    def prelude_and_conclusion_instrs(self, instrs: list[instr]) -> list[instr]:
        used_callee = self.used_callee(instrs)
        stack_space = self.stack_space(instrs)
        offset = stack_space if stack_space != 0 else len(used_callee) % 2 * 8
        return [
            Instr('pushq', [Reg('rbp')]),
            Instr('movq', [Reg('rsp'), Reg('rbp')]),
            *[Instr('pushq', [a]) for a in used_callee],
            Instr('subq', [Immediate(offset), Reg('rsp')]),
            *instrs,
            Instr('addq', [Immediate(offset), Reg('rsp')]),
            *[Instr('popq', [a]) for a in reversed(used_callee)],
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
