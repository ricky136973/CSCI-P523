import inspect
import sys
from ast import (
    AST,
    Add,
    And,
    AnnAssign,
    Assign,
    Attribute,
    BinOp,
    BoolOp,
    Break,
    Call,
    Compare,
    Constant,
    Eq,
    Expr,
    Expression,
    FunctionDef,
    Gt,
    GtE,
    If,
    IfExp,
    Is,
    IsNot,
    Lambda,
    List,
    Load,
    Lt,
    LtE,
    Module,
    Mult,
    Name,
    NodeTransformer,
    NodeVisitor,
    Not,
    NotEq,
    Or,
    Return,
    Store,
    Sub,
    Subscript,
    Tuple,
    UnaryOp,
    USub,
    While,
    boolop,
    cmpop,
    expr,
    fix_missing_locations,
    operator,
    parse,
    stmt,
)
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    ClassVar,
    Generic,
    Optional,
    Protocol,
    TypeVar,
    cast,
    runtime_checkable,
)

import utils
import x86_ast
from dataflow_analysis import analyze_dataflow
from graph import topological_sort
from utils import (
    Allocate,
    AllocateArray,
    AllocateClosure,
    AnnLambda,
    AnyType,
    Begin,
    BoolType,
    Bottom,
    Closure,
    Collect,
    CProgramDefs,
    FunctionType,
    FunRef,
    GlobalValue,
    Goto,
    Inject,
    IntType,
    ListType,
    Project,
    TagOf,
    TailCall,
    TupleType,
    Type,
    UncheckedCast,
    Uninitialized,
    ValueOf,
    VoidType,
    builtin_functions,
    generate_name,
)
from x86_ast import *

FLAGS = {
    'partial_eval': True,
    'dynamic': False,
    'optimize_known_calls': True,
    'constant_propagation': True,
    'remove_jumps': True,
}

Binding = tuple[Name, expr]
Temporaries = list[Binding]

AnnLambda._fields = ('params', 'ret_type', 'body')
Begin._fields = ('body', 'result')
TagOf._fields = ('value',)
ValueOf._fields = ('value',)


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
    used_callee: list[Reg]
    stack_space: int
    root_space: int

    def __init__(
        self,
        name: str,
        body: dict[str, list[instr]],
        var_types: dict[str, Type] = {},
    ):
        super().__init__(
            name, [], cast(Any, body), IntType(), var_types
        )
        self.used_callee = []
        self.stack_space = 0
        self.root_space = 0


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
    TupleType, ListType, AnyType
)

UNBOXED_TYPES = (
    IntType, BoolType, VoidType, Bottom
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


def tagof(ty: Type) -> int:
    match ty:
        case IntType():
            return 0b001
        case BoolType():
            return 0b100
        case TupleType():
            return 0b010
        case FunctionType():
            return 0b011
        case VoidType():
            return 0b101
        case ListType():
            return 0b110
        case _:
            raise ValueError(
                f"tagof: unexpected {repr(ty)}"
            )


def Type_eq(self: Type, value: object) -> bool:
    match self, value:
        case (
            IntType(), IntType()
        ) | (
            BoolType(), BoolType()
        ) | (
            VoidType(), VoidType()
        ):
            return True
        case ListType(elt_type1), ListType(elt_type2):
            return elt_type1 == elt_type2
        case TupleType(types1), TupleType(types2):
            return types1 == types2
        case (
            FunctionType(param_types1, ret_type1),
            FunctionType(param_types2, ret_type2),
        ):
            return param_types1 == param_types2 and ret_type1 == ret_type2
        case _:
            return False


Type.__eq__ = Type_eq


class Quote(NodeTransformer):

    def __init__(self, globals_: dict[str, Any], locals_: dict[str, Any]):
        self._globals = globals_
        self._locals = locals_

    def visit_Expr(self, node: Expr) -> AST:
        match node.value:
            case Call(Name('__collect__'), [Constant(int(size))]):
                return Collect(size)
            case _:
                return self.generic_visit(node)

    def visit_Subscript(self, node: Subscript) -> AST:
        match node:
            case Subscript(Name('__unquote__'), slice):
                return eval(
                    compile(Expression(slice), '<string>', 'eval'),
                    self._globals,
                    self._locals,
                )
            case _:
                return self.generic_visit(node)

    def visit_Attribute(self, node: Attribute) -> AST:
        match node:
            case Attribute(Name('__global__'), attr, Load()):
                return GlobalValue(attr)
            case _:
                return self.generic_visit(node)


def quote(source: str) -> Module:
    currentframe = inspect.currentframe()
    assert currentframe is not None
    back = currentframe.f_back
    assert back is not None
    return Quote(back.f_globals, back.f_locals).visit(parse(source))


class Compiler:

    ############################################################################
    # Partial Eval
    ############################################################################

    class PartialEval(NodeTransformer):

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
                    raise ValueError(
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
                    raise ValueError(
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

        def visit_UnaryOp(self, node: UnaryOp) -> AST:
            match node.op:
                case USub():
                    return self.pe_neg(self.visit(node.operand))
                case Not():
                    return self.pe_not(self.visit(node.operand))
                case _:
                    return self.generic_visit(node)

        def visit_BinOp(self, node: BinOp) -> AST:
            match node.op:
                case Add():
                    return self.pe_add(
                        self.visit(node.left), self.visit(node.right)
                    )
                case Sub():
                    return self.pe_sub(
                        self.visit(node.left), self.visit(node.right)
                    )
                case Mult():
                    return self.pe_mul(
                        self.visit(node.left), self.visit(node.right)
                    )
                case _:
                    return self.generic_visit(node)

        def pe_and(self, left: expr, right: expr) -> expr:
            match left, right:
                case (
                    Constant(False), _
                ) | (
                    BinOp(And(), [_, Constant(False)]), _
                ):
                    return left
                case (Constant(True), e) | (e, Constant(True)):
                    return e
                case _:
                    return BoolOp(And(), [left, right])

        def pe_or(self, left: expr, right: expr) -> expr:
            match left, right:
                case (
                    Constant(True), _
                ) | (
                    BinOp(Or(), [_, Constant(True)]), _
                ):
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

        def visit_BoolOp(self, node: BoolOp) -> AST:
            left = self.visit(node.values[0])
            for right in node.values[1:]:
                left = self.pe_boolop(node.op, left, self.visit(right))
            return left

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
                    raise ValueError(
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

        def visit_Compare(self, node: Compare) -> AST:
            match node.left, node.ops, node.comparators:
                case left, [op], [right]:
                    return self.pe_cmp(self.visit(left), op, self.visit(right))
                case _:
                    return self.generic_visit(node)

        def visit_IfExp(self, node: IfExp) -> AST:
            match self.visit(node.test):
                case Constant(bool(value)):
                    return (
                        self.visit(node.body)
                        if value else
                        self.visit(node.orelse)
                    )
                case _:
                    return self.generic_visit(node)

    if FLAGS['partial_eval']:
        def partial_eval(self, p: Module) -> Module:
            return fix_missing_locations(self.PartialEval().visit(p))

    ############################################################################
    # Shrink
    ############################################################################

    class Shrink(NodeTransformer):

        def shrink_boolop(self, op: boolop, left: expr, right: expr) -> expr:
            match op:
                case And():
                    return IfExp(left, right, Constant(False))
                case Or():
                    return IfExp(left, Constant(True), right)
                case _:
                    raise ValueError(
                        f"shrink_boolop: unexpected {repr(op)}"
                    )

        def visit_BoolOp(self, node: BoolOp) -> AST:
            left = self.visit(node.values[0])
            for right in node.values[1:]:
                left = self.shrink_boolop(node.op, left, self.visit(right))
            return left

        def visit_Module(self, node: Module) -> AST:
            body = [self.visit(s) for s in node.body]
            defs = [f for f in body if isinstance(f, FunctionDef)]
            main = FunctionDef(
                'main',
                cast(Any, []),
                [
                    *[s for s in body if not isinstance(s, FunctionDef)],
                    Return(Constant(0)),
                ],
                [],
                IntType(),
            )
            return Module([*defs, main])

    def shrink(self, p: Module) -> Module:
        return fix_missing_locations(self.Shrink().visit(p))

    ############################################################################
    # Uniquify
    ############################################################################

    class Uniquify(NodeTransformer):

        def __init__(self):
            self.env: dict[str, str] = {}
            self.funcs: set[str] = builtin_functions.copy()

        def visit_Name(self, node: Name) -> AST:
            if node.id in self.funcs:
                return node
            if node.id not in self.env:
                self.env[node.id] = generate_name(node.id)
            return Name(self.env[node.id])

        def visit_Lambda(self, node: Lambda) -> AST:
            env = self.env.copy()
            args = cast(list[str], node.args)
            self.env.update({arg: generate_name(arg) for arg in args})
            args = [self.env[arg] for arg in args]
            body = self.visit(node.body)
            self.env = env
            return Lambda(cast(Any, args), body)

        def visit_FunctionDef(self, node: FunctionDef) -> AST:
            env = self.env.copy()
            args = cast(list[tuple[str, Type]], node.args)
            self.env.update({
                arg: generate_name(arg)
                for arg, _ in cast(list[tuple[str, Type]], node.args)
            })
            args = [(self.env[arg], ty) for arg, ty in args]
            body = [self.visit(s) for s in node.body]
            self.env = env
            return FunctionDef(
                node.name,
                cast(Any, args),
                body,
                node.decorator_list,
                node.returns,
            )

        def visit_Module(self, node: Module) -> AST:
            self.funcs |= {
                f.name for f in node.body if isinstance(f, FunctionDef)
            }
            return self.generic_visit(node)

    def uniquify(self, p: Module) -> Module:
        return fix_missing_locations(self.Uniquify().visit(p))

    ############################################################################
    # Reveal Functions
    ############################################################################

    class RevealFunctions(NodeTransformer):

        def __init__(self):
            self.env: dict[str, FunctionDef] = {}

        def visit_Name(self, node: Name) -> AST:
            if node.id in self.env:
                f = self.env[node.id]
                return FunRef(f.name, len(cast(Any, f.args)))
            else:
                return node

        def visit_Module(self, node: Module) -> AST:
            self.env = {
                f.name: f for f in node.body if isinstance(f, FunctionDef)
            }
            return self.generic_visit(node)

    def reveal_functions(self, p: Module) -> Module:
        return fix_missing_locations(self.RevealFunctions().visit(p))

    ############################################################################
    # Overload Resolution
    ############################################################################

    class Resolve(NodeTransformer):

        def visit_Call(self, node: Call) -> AST:
            if isinstance(node.func, Name) and node.func.id == 'len':
                return Call(
                    Name(
                        'array_len'
                        if isinstance(typeof(node.args[0]), ListType) else
                        'len'
                    ),
                    [self.visit(node.args[0])]
                )
            else:
                return self.generic_visit(node)

        def visit_Subscript(self, node: Subscript) -> AST:
            match node:
                case (
                    Subscript(value, slice, Load())
                ) if isinstance(typeof(value), ListType):
                    return Call(
                        Name('array_load'),
                        [self.visit(value), self.visit(slice)],
                    )
                case _:
                    return self.generic_visit(node)

        def visit_Assign(self, node: Assign) -> AST:
            match node.targets:
                case (
                    [Subscript(target, slice, Store())]
                ) if isinstance(typeof(target), ListType):
                    return Expr(
                        Call(
                            Name('array_store'),
                            [
                                self.visit(target),
                                self.visit(slice),
                                self.visit(node.value),
                            ],
                        )
                    )
                case _:
                    return self.generic_visit(node)

        def visit_AnnAssign(self, node: AnnAssign) -> AST:
            match node.target:
                case (
                    Subscript(target, slice, Store())
                ) if isinstance(typeof(target), ListType):
                    if node.value is None:
                        return node
                    return Expr(
                        Call(
                            Name('array_store'),
                            [
                                self.visit(target),
                                self.visit(slice),
                                self.visit(node.value),
                            ],
                        )
                    )
                case _:
                    return self.generic_visit(node)

    def resolve(self, p: Module) -> Module:
        return fix_missing_locations(self.Resolve().visit(p))

    ############################################################################
    # Bounds Checking
    ############################################################################

    class CheckBounds(NodeTransformer):

        def cb_array_load(self, value: expr, slice: expr) -> expr:
            array = Name(generate_name('__array'))
            index = Name(generate_name('__index'))
            result = Name(generate_name('__result'))
            source = """
__unquote__[array] = __unquote__[value]
__unquote__[index] = __unquote__[slice]
if __unquote__[index] >= 0:
    if __unquote__[index] < array_len(__unquote__[array]):
        __unquote__[result] = array_load(
            __unquote__[array], __unquote__[index]
        )
    else:
        exit()
else:
    exit()
"""
            return Begin(quote(source).body, result)

        def cb_array_store(
            self, target: expr, slice: expr, value: expr
        ) -> expr:
            array = Name(generate_name('__array'))
            index = Name(generate_name('__index'))
            source = """
__unquote__[array] = __unquote__[target]
__unquote__[index] = __unquote__[slice]
if __unquote__[index] >= 0:
    if __unquote__[index] < array_len(__unquote__[array]):
        array_store(
            __unquote__[array], __unquote__[index], __unquote__[value]
        )
    else:
        exit()
else:
    exit()
"""
            return Begin(quote(source).body, Constant(0))

        def visit_Call(self, node: Call) -> AST:
            match node:
                case Call(Name('array_load'), [value, slice]):
                    return self.cb_array_load(
                        self.visit(value), self.visit(slice)
                    )
                case Call(Name('array_store'), [target, slice, value]):
                    return self.cb_array_store(
                        self.visit(target),
                        self.visit(slice),
                        self.visit(value),
                    )
                case _:
                    return self.generic_visit(node)

    def check_bounds(self, p: Module) -> Module:
        return fix_missing_locations(self.CheckBounds().visit(p))

    ############################################################################
    # Cast Insertion
    ############################################################################

    class CastInsert(NodeTransformer):

        def visit_Constant(self, node: Constant) -> AST:
            match node:
                case Constant(bool()):
                    return Inject(node, BoolType())
                case Constant(int()):
                    return Inject(node, IntType())
                case _:
                    return node

        def visit_UnaryOp(self, node: UnaryOp) -> AST:
            operand = self.visit(node.operand)
            match node.op:
                case USub():
                    return Inject(Project(operand, IntType()), IntType())
                case Not():
                    return Inject(Project(operand, BoolType()), BoolType())
                case op:
                    return UnaryOp(op, operand)

        def visit_BinOp(self, node: BinOp) -> AST:
            left = self.visit(node.left)
            right = self.visit(node.right)
            match node.op:
                case Add() | Sub() | Mult():
                    return Inject(
                        BinOp(
                            Project(left, IntType()),
                            node.op,
                            Project(right, IntType()),
                        ),
                        IntType(),
                    )
                case op:
                    return BinOp(left, op, right)

        def visit_Compare(self, node: Compare) -> Any:
            left = self.visit(node.left)
            ops = [self.visit(op) for op in node.ops]
            comparators = [self.visit(c) for c in node.comparators]
            for op in ops:
                if op in (Lt(), LtE(), Gt(), GtE()):
                    return Inject(
                        Compare(
                            Project(left, IntType()),
                            ops,
                            [Project(c, IntType()) for c in comparators],
                        ),
                        BoolType(),
                    )
            return Inject(Compare(left, ops, comparators), BoolType())

        def visit_IfExp(self, node: IfExp) -> AST:
            return IfExp(
                Project(self.visit(node.test), BoolType()),
                self.visit(node.body),
                self.visit(node.orelse),
            )

        def visit_Tuple(self, node: Tuple) -> AST:
            elts = [self.visit(e) for e in node.elts]
            return Inject(
                Tuple(elts, Load()), TupleType([AnyType()] * len(elts))
            )

        def visit_List(self, node: List) -> AST:
            elts = [self.visit(e) for e in node.elts]
            return Inject(List(elts, Load()), ListType(AnyType()))

        def visit_Lambda(self, node: Lambda) -> AST:
            params: list[tuple[str, Type]] = [
                (arg, AnyType()) for arg in cast(list[str], node.args)
            ]
            body = self.visit(node.body)
            return Inject(
                AnnLambda(params, AnyType(), body),
                FunctionType([AnyType()] * len(params), AnyType()),
            )

        def visit_Call(self, node: Call) -> AST:
            func = self.visit(node.func)
            args = [self.visit(arg) for arg in node.args]
            match func, args:
                case Name('input_int'), []:
                    return Inject(Call(func, []), IntType())
                case Name('print'), [arg]:
                    return Inject(
                        Call(func, [Project(arg, IntType())]), VoidType()
                    )
                case Name('len'), [arg]:
                    return Inject(
                        Call(Name('len'), [Project(arg, TupleType([]))]),
                        IntType(),
                    )
                case Name('array_len'), [arg]:
                    return Inject(
                        Call(
                            Name('array_len'),
                            [Project(arg, ListType(AnyType()))],
                        ),
                        IntType(),
                    )
                case Name('array_load'), [value, slice]:
                    return Call(Name('array_load'), [
                        Project(value, ListType(AnyType())),
                        Project(slice, IntType()),
                    ])
                case Name('array_store'), [target, slice, value]:
                    return Inject(
                        Call(Name('array_store'), [
                            Project(target, ListType(AnyType())),
                            Project(slice, IntType()),
                            value,
                        ]),
                        VoidType(),
                    )
                case Name(), _:
                    return Call(func, args)
                case _:
                    func = Project(
                        func, FunctionType([AnyType()] * len(args), AnyType())
                    )
                    return Call(func, args)

        def visit_Subscript(self, node: Subscript) -> AST:
            return Call(Name('any_load'), [
                self.visit(node.value),
                Project(self.visit(node.slice), IntType()),
            ])

        def visit_If(self, node: If) -> AST:
            return If(
                Project(self.visit(node.test), BoolType()),
                [self.visit(s) for s in node.body],
                [self.visit(s) for s in node.orelse],
            )

        def visit_While(self, node: While) -> AST:
            return While(
                Project(self.visit(node.test), BoolType()),
                [self.visit(s) for s in node.body],
                [self.visit(s) for s in node.orelse],
            )

    if FLAGS['dynamic']:
        def cast_insert(self, p: Module) -> Module:
            return fix_missing_locations(self.CastInsert().visit(p))

    ############################################################################
    # Reveal Casts
    ############################################################################

    class RevealCasts(NodeTransformer):

        def visit_Inject(self, node: Inject) -> AST:
            return Call(Name('make_any'), [
                self.visit(node.value), Constant(tagof(node.typ))
            ])

        def visit_Project(self, node: Project) -> AST:
            match node.value:
                case Inject(value, typ) if typ == node.typ:
                    return self.visit(value)
            tmp = Name(generate_name('__tmp'))
            value = ValueOf(tmp, node.typ)
            exit = Expr(Call(Name('exit'), []))
            body: list[stmt] = [
                Assign([tmp], self.visit(node.value)),
                If(
                    Compare(
                        TagOf(tmp), [NotEq()], [Constant(tagof(node.typ))]
                    ),
                    [exit],
                    [],
                )
            ]
            match node.typ:
                case TupleType(types):
                    body.append(If(
                        Compare(
                            Call(Name('len'), [value]),
                            [NotEq()],
                            [Constant(len(types))],
                        ),
                        [exit],
                        [],
                    ))
                case FunctionType(param_types):
                    body.append(If(
                        Compare(
                            Call(Name('arity'), [value]),
                            [NotEq()],
                            [Constant(len(param_types))],
                        ),
                        [exit],
                        [],
                    ))
            return Begin(body, value)

        def visit_Call(self, node: Call) -> AST:
            func = self.visit(node.func)
            args = [self.visit(arg) for arg in node.args]
            match func, args:
                case Name('any_load'), [value, slice]:
                    tmp = Name(generate_name('__tmp'))
                    index = Name(generate_name('__index'))
                    return Begin([
                        Assign([tmp], value),
                        Assign([index], slice),
                        If(
                            Compare(
                                TagOf(tmp),
                                [NotEq()],
                                [Constant(tagof(TupleType([])))],
                            ),
                            [Expr(Call(Name('exit'), []))],
                            [],
                        ),
                        If(
                            Compare(index, [Lt()], [Constant(0)]),
                            [Expr(Call(Name('exit'), []))],
                            [],
                        ),
                        If(
                            Compare(
                                index, [GtE()], [Call(Name('any_len'), [tmp])]
                            ),
                            [Expr(Call(Name('exit'), []))],
                            [],
                        ),
                    ], Call(Name('any_load_unsafe'), [tmp, index]))
                case _:
                    return Call(func, args)

    if FLAGS['dynamic']:
        def reveal_casts(self, p: Module) -> Module:
            return fix_missing_locations(self.RevealCasts().visit(p))

    ############################################################################
    # Assignment Conversion
    ############################################################################

    class FreeVariables(NodeVisitor):

        def __init__(self):
            self.free_vars: dict[str, Type] = {}

        def get(self) -> dict[str, Type]:
            return self.free_vars

        def visit(self, node: AST):
            super().visit(node)
            return self

        def visit_Name(self, node: Name):
            self.free_vars[node.id] = typeof(node)

        def visit_Lambda(self, node: Lambda):
            self.visit(node.body)
            for arg in cast(list[str], node.args):
                self.free_vars.pop(arg, None)

        def visit_AnnLambda(self, node: AnnLambda):
            self.visit(node.body)
            for arg, _ in node.params:
                self.free_vars.pop(arg, None)

    class FreeInLambda(NodeVisitor):

        def __init__(self):
            self.free_vars: dict[str, Type] = {}

        def get(self) -> dict[str, Type]:
            return self.free_vars

        def visit(self, node: AST):
            super().visit(node)
            return self

        def visit_Lambda(self, node: Lambda):
            self.free_vars |= Compiler.FreeVariables().visit(node.body).get()

        def visit_AnnLambda(self, node: AnnLambda):
            self.free_vars |= Compiler.FreeVariables().visit(node.body).get()

    class ConvertAssignments(NodeTransformer):

        def __init__(self):
            self.convert_vars: dict[str, Type] = {}

        def assigned_vars_exp(self, e: expr) -> dict[str, Type]:
            match e:
                case Name(id):
                    return {id: typeof(e)}
                case Subscript(value, _, _) | Attribute(value, _, _):
                    return self.assigned_vars_exp(value)
                case _:
                    return {}

        def assigned_vars_stmt(self, s: stmt) -> dict[str, Type]:
            match s:
                case Assign(targets, _):
                    return {
                        var: ty
                        for target in targets
                        for var, ty in self.assigned_vars_exp(target).items()
                    }
                case AnnAssign(target):
                    return self.assigned_vars_exp(target)
                case _:
                    return {}

        def visit_Name(self, node: Name) -> AST:
            if node.id in self.convert_vars:
                return Subscript(node, Constant(0), Load())
            else:
                return node

        def visit_target(self, node: expr) -> Any:
            match node:
                case Name(id) if id in self.convert_vars:
                    return Subscript(node, Constant(0), Store())
                case _:
                    return self.visit(node)

        def visit_Assign(self, node: Assign) -> AST:
            return Assign(
                [self.visit_target(target) for target in node.targets],
                self.visit(node.value),
            )

        def visit_AnnAssign(self, node: AnnAssign) -> AST:
            return AnnAssign(
                self.visit_target(node.target),
                node.annotation,
                None if node.value is None else self.visit(node.value),
                node.simple,
            )

        def visit_FunctionDef(self, node: FunctionDef) -> AST:
            free_vars = Compiler.FreeInLambda().visit(node).get()
            assigned_vars = {
                var: ty
                for s in node.body
                for var, ty in self.assigned_vars_stmt(s).items()
            }
            self.convert_vars = {
                var: ty
                for var, ty in free_vars.items()
                if var in assigned_vars
            }
            args = cast(list[tuple[str, Type]], node.args)
            convert_args = {
                var: generate_name(var)
                for var, _ in args if var in self.convert_vars
            }
            assigns = [
                Assign(
                    [Name(var)],
                    Tuple(
                        [
                            Name(convert_args[var])
                            if var in convert_args else
                            Uninitialized(ty)
                        ],
                        Load(),
                    ),
                )
                for var, ty in self.convert_vars.items()
            ]
            args = [(convert_args.get(var, var), ty) for var, ty in args]
            node_ = cast(FunctionDef, self.generic_visit(node))
            node_.args = cast(Any, args)
            node_.body = assigns + node_.body
            self.convert_vars.clear()
            return node_

    def convert_assignments(self, p: Module) -> Module:
        return fix_missing_locations(self.ConvertAssignments().visit(p))

    ############################################################################
    # Closure Conversion
    ############################################################################

    class Escapes(NodeVisitor):
        escapes: set[str] = set()

        def get(self) -> set[str]:
            return self.escapes

        def visit(self, node: AST):
            super().visit(node)
            return self

        def visit_FunRef(self, node: FunRef):
            self.escapes.add(node.name)

        def visit_Call(self, node: Call):
            if not isinstance(node.func, (Name, FunRef)):
                self.visit(node.func)
            for arg in node.args:
                self.visit(arg)

    class CovertToClosures(NodeTransformer):

        def __init__(self):
            self.defs: list[FunctionDef] = []
            self.escapes: set[str] = set()
            self.clos_env: dict[str, Closure] = {}

        def visit_Type(self, ty: Type) -> Type:
            match ty:
                case FunctionType(param_types, ret_type):
                    return TupleType([FunctionType(
                        [TupleType([]), *param_types], ret_type
                    )])
                case TupleType(types):
                    return TupleType([self.visit_Type(t) for t in types])
                case ListType(elt_type):
                    return ListType(self.visit_Type(elt_type))
                case _:
                    return ty

        def visit_FunRef(self, node: FunRef) -> AST:
            return (
                Closure(node.arity, [node])
                if node.name in self.escapes else
                node
            )

        def visit_Lambda(self, node: Lambda) -> AST:
            name = generate_name('__lambda')
            ty = cast(FunctionType, typeof(node))
            env = generate_name('__env')
            free_vars = Compiler.FreeVariables().visit(node).get()
            param_types = [self.visit_Type(ty) for ty in ty.param_types]
            args = [*zip(cast(list[str], node.args), param_types)]
            clos_type = TupleType([Bottom(), *free_vars.values()])
            args.insert(0, (env, clos_type))
            body: list[stmt] = [
                Assign(
                    [Name(var)], Subscript(Name(env), Constant(i), Load())
                )
                for i, var in enumerate(free_vars, 1)
            ]
            body.append(Return(Compiler.CovertToClosures().visit(node.body)))
            ret_type = self.visit_Type(ty.ret_type)
            self.defs.append(FunctionDef(
                name, cast(Any, args), body, [], ret_type
            ))
            arity = len(args) - 1
            func = FunRef(name, arity)
            func_type = FunctionType([clos_type, *param_types], ret_type)
            func.has_type = func_type  # type: ignore
            return Closure(arity, [func, *[Name(var) for var in free_vars]])

        def visit_AnnLambda(self, node: AnnLambda) -> AST:
            return self.visit_Lambda(Lambda(
                cast(Any, [arg for arg, _ in node.params]), node.body
            ))

        def visit_Call(self, node: Call) -> AST:
            if (
                isinstance(node.func, Name) and
                node.func.id in builtin_functions or
                isinstance(node.func, FunRef) and
                node.func.name not in self.escapes
            ):
                return self.generic_visit(node)
            args = [self.visit(arg) for arg in node.args]
            if (
                FLAGS['optimize_known_calls'] and
                isinstance(node.func, Name) and
                node.func.id in self.clos_env
            ):
                func = self.clos_env[node.func.id].args[0]
                ty = cast(FunctionType, typeof(func)).param_types[0]
                return Call(func, [UncheckedCast(node.func, ty), *args])
            clos = Name(generate_name('__clos'))
            return Begin(
                [Assign([clos], self.visit(node.func))],
                Call(
                    Subscript(clos, Constant(0), Load()),
                    [clos, *args],
                )
            )

        def visit_Assign(self, node: Assign) -> AST:
            node_ = cast(Assign, self.generic_visit(node))
            match node_:
                case Assign([Name(id)], value):
                    if isinstance(value, Closure):
                        self.clos_env[id] = value
                    elif id in self.clos_env:
                        del self.clos_env[id]
            return node_

        def visit_AnnAssign(self, node: AnnAssign) -> AST:
            if node.value is None:
                return self.generic_visit(node)
            target = self.visit(node.target)
            if isinstance(node.annotation, FunctionType):
                self.returns = node.annotation.ret_type
            value = self.visit(node.value)
            if isinstance(target, Name):
                if isinstance(value, Closure):
                    self.clos_env[target.id] = value
                elif target.id in self.clos_env:
                    del self.clos_env[target.id]
            return Assign([target], value)

        def visit_If(self, node: If) -> AST:
            test = self.visit(node.test)
            clos_env = self.clos_env.copy()
            body = [self.visit(s) for s in node.body]
            self.clos_env, clos_env = clos_env, self.clos_env.copy()
            orelse = [self.visit(s) for s in node.orelse]
            for id, clos in clos_env.items():
                if id in self.clos_env and self.clos_env[id] != clos:
                    del self.clos_env[id]
            return If(test, body, orelse)

        def visit_While(self, node: While) -> AST:
            clos_env = self.clos_env.copy()
            self.clos_env.clear()
            body = [self.visit(s) for s in node.body]
            for id, clos in clos_env.items():
                if id in self.clos_env and self.clos_env[id] != clos:
                    del self.clos_env[id]
            orelse = [self.visit(s) for s in node.orelse]
            self.clos_env.clear()
            return While(self.visit(node.test), body, orelse)

        def visit_FunctionDef(self, node: FunctionDef) -> AST:
            clos_env = self.clos_env.copy()
            node_ = cast(FunctionDef, self.generic_visit(node))
            args = cast(list[tuple[str, Type]], node_.args)
            args = [(arg, self.visit_Type(ty)) for arg, ty in args]
            returns = node_.returns
            if returns is not None:
                returns = self.visit_Type(cast(Type, returns))
            if node_.name in self.escapes:
                args.insert(0, (generate_name('__env'), TupleType([Bottom()])))
            node_.args = cast(Any, args)
            node_.returns = returns
            self.clos_env = clos_env
            return node_

        def visit_Module(self, node: Module) -> AST:
            self.escapes = Compiler.Escapes().visit(node).get()
            body = [self.visit(s) for s in node.body]
            return Module([*self.defs, *body])

    def convert_to_closures(self, p: Module) -> Module:
        return fix_missing_locations(self.CovertToClosures().visit(p))

    ############################################################################
    # Limit Functions
    ############################################################################

    class LimitFunctions(NodeTransformer):

        def visit_Call(self, node: Call) -> AST:
            if len(node.args) > 6:
                args = [*node.args[:5], Tuple(node.args[5:], Load())]
                return Call(
                    self.visit(node.func),
                    [self.visit(arg) for arg in args],
                )
            else:
                return self.generic_visit(node)

        def visit_FunctionDef(self, node: FunctionDef) -> AST:
            args = cast(list[tuple[str, Type]], node.args)
            if len(args) > 6:
                args_id = generate_name('__args')
                body = [
                    Assign(
                        [Name(id)],
                        Subscript(Name(args_id), Constant(i), Load()),
                    )
                    for i, (id, _) in enumerate(args[5:])
                ] + node.body
                args = [
                    *args[:5],
                    (args_id, TupleType([ty for _, ty in args[5:]])),
                ]
                return self.generic_visit(FunctionDef(
                    node.name,
                    cast(Any, args),
                    body,
                    node.decorator_list,
                    node.returns,
                ))
            else:
                return self.generic_visit(node)

    def limit_functions(self, p: Module) -> Module:
        return fix_missing_locations(self.LimitFunctions().visit(p))

    ############################################################################
    # Expose Allocations
    ############################################################################

    class ExposeAllocation(NodeTransformer):

        def allocate(
            self, elts: list[expr], alloc: expr
        ) -> tuple[Begin, list[Name]]:
            length = len(elts)
            size = length * 8 + 8
            tmps = [
                (Name(generate_name('__init')), self.visit(elt))
                for elt in elts
            ]
            result = Name(generate_name('__alloc'))
            source = f"""
if __global__.free_ptr + {size} < __global__.fromspace_end:
    0
else:
    __collect__({size})
__unquote__[result] = __unquote__[alloc]
"""
            node = Begin([
                *[Assign([tmp], e) for tmp, e in tmps],
                *quote(source).body,
            ], result)
            return node, [tmp for tmp, _ in tmps]

        def visit_Tuple(self, node: Tuple) -> AST:
            if not isinstance(node.ctx, Load):
                return self.generic_visit(node)
            node_, tmps = self.allocate(
                node.elts, Allocate(len(node.elts), typeof(node))
            )
            node_.body += [
                Assign([Subscript(node_.result, Constant(i), Store())], tmp)
                for i, tmp in enumerate(tmps)
            ]
            return node_

        def visit_List(self, node: List) -> AST:
            if not isinstance(node.ctx, Load):
                return self.generic_visit(node)
            node_, tmps = self.allocate(
                node.elts, AllocateArray(len(node.elts), typeof(node))
            )
            node_.body += [
                Expr(Call(
                    Name('array_store'), [node_.result, Constant(i), tmp]
                ))
                for i, tmp in enumerate(tmps)
            ]
            return node_

        def visit_Closure(self, node: Closure) -> AST:
            ty = cast(FunctionType, cast(TupleType, typeof(node)).types[0])
            ty.param_types[0] = TupleType([Bottom()])
            node_, tmps = self.allocate(
                node.args,
                AllocateClosure(
                    len(node.args),
                    TupleType(
                        [Bottom(), *[typeof(arg) for arg in node.args[1:]]]
                    ),
                    node.arity,
                ),
            )
            node_.body += [
                Assign([Subscript(node_.result, Constant(i), Store())], tmp)
                for i, tmp in enumerate(tmps)
            ]
            return UncheckedCast(node_, TupleType([ty]))

    def expose_allocation(self, p: Module) -> Module:
        return fix_missing_locations(self.ExposeAllocation().visit(p))

    ############################################################################
    # Remove Complex Operands
    ############################################################################

    def rco_atom(
        self, e: expr, tmps: Temporaries, need_atomic: bool
    ) -> tuple[expr, Temporaries]:
        if need_atomic:
            tmp = Name(generate_name('__tmp'))
            return tmp, tmps + [(tmp, e)]
        else:
            return e, tmps

    def tmps_to_stmts(self, tmps: Temporaries) -> list[stmt]:
        return [Assign([tmp], e) for tmp, e in tmps]

    def rco_exp(self, e: expr, need_atomic: bool) -> tuple[expr, Temporaries]:
        match e:
            case Constant() | Name() | GlobalValue():
                return e, []
            case Call(func, args):
                func, tmps = self.rco_exp(func, True)
                args = []
                for arg in e.args:
                    arg, tmps_arg = self.rco_exp(arg, True)
                    args.append(arg)
                    tmps += tmps_arg
                return self.rco_atom(Call(func, args), tmps, need_atomic)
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
            case Subscript(value, slice, Load()):
                value, tmps_value = self.rco_exp(value, True)
                slice, tmps_slice = self.rco_exp(slice, True)
                return self.rco_atom(
                    Subscript(value, slice, Load()),
                    tmps_value + tmps_slice,
                    need_atomic,
                )
            case Begin(body, result):
                body = [s for s in body for s in self.rco_stmt(s)]
                result, tmps = self.rco_exp(result, False)
                body += self.tmps_to_stmts(tmps)
                if need_atomic:
                    tmp = Name(generate_name('__tmp'))
                    return tmp, [(tmp, Begin(body, result))]
                return Begin(body, result), []
            case UncheckedCast(value, ty):
                value, tmps = self.rco_exp(value, True)
                return self.rco_atom(
                    UncheckedCast(value, ty), tmps, need_atomic
                )
            case _:
                return self.rco_atom(e, [], need_atomic)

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
            case Assign([Name(id)], value):
                value, tmps = self.rco_exp(value, False)
                return [
                    *self.tmps_to_stmts(tmps),
                    Assign([Name(id)], value),
                ]
            case Assign([Subscript(target, slice, Store())], value):
                target, tmps_target = self.rco_exp(target, True)
                slice, tmps_slice = self.rco_exp(slice, True)
                value, tmps_value = self.rco_exp(value, True)
                tmps = tmps_target + tmps_slice + tmps_value
                return [
                    *self.tmps_to_stmts(tmps),
                    Assign([Subscript(target, slice, Store())], value),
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
                raise ValueError(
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
        breakto: Optional[Promise[list[stmt]]],
    ) -> Promise[list[stmt]]:
        EFFECTFUL_TYPES = (
            Call, Allocate, AllocateArray, AllocateClosure
        )
        match e:
            case IfExp(test, body, orelse):
                goto = self.create_block(cont, basic_blocks)
                body = self.explicate_effect(
                    body, goto, basic_blocks, breakto
                )
                orelse = self.explicate_effect(
                    orelse, goto, basic_blocks, breakto
                )
                return self.explicate_pred(
                    test, body, orelse, basic_blocks, breakto
                )
            case Begin(body, result):
                return self.explicate_stmts(
                    body,
                    self.explicate_effect(result, cont, basic_blocks, breakto),
                    basic_blocks,
                    breakto,
                )
            case _:
                return (
                    Promise(lambda: [Expr(e), *cont.force()])
                    if isinstance(e, EFFECTFUL_TYPES) else cont
                )

    def explicate_assign(
        self,
        value: expr,
        target: expr,
        cont: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]],
        breakto: Optional[Promise[list[stmt]]],
    ) -> Promise[list[stmt]]:
        match value:
            case IfExp(test, body, orelse):
                goto = self.create_block(cont, basic_blocks)
                body = self.explicate_assign(
                    body, target, goto, basic_blocks, breakto
                )
                orelse = self.explicate_assign(
                    orelse, target, goto, basic_blocks, breakto
                )
                return self.explicate_pred(
                    test, body, orelse, basic_blocks, breakto
                )
            case Begin(body, result):
                return self.explicate_stmts(
                    body,
                    self.explicate_assign(
                        result, target, cont, basic_blocks, breakto
                    ),
                    basic_blocks,
                    breakto,
                )
            case _:
                return Promise(lambda: [Assign([target], value), *cont.force()])

    def explicate_pred(
        self,
        test: expr,
        body: Promise[list[stmt]],
        orelse: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]],
        breakto: Optional[Promise[list[stmt]]],
    ) -> Promise[list[stmt]]:
        match test:
            case Constant(bool(value)):
                return body if value else orelse
            case UnaryOp(Not(), operand):
                return self.explicate_pred(
                    operand, orelse, body, basic_blocks, breakto
                )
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
                    body_inner, goto_body, goto_orelse, basic_blocks, breakto
                )
                orelse_inner = self.explicate_pred(
                    orelse_inner, goto_body, goto_orelse, basic_blocks, breakto
                )
                return self.explicate_pred(
                    test_inner, body_inner, orelse_inner, basic_blocks, breakto
                )
            case Begin(body_inner, result):
                goto_body = self.create_block(body, basic_blocks)
                goto_orelse = self.create_block(orelse, basic_blocks)
                return self.explicate_stmts(
                    body_inner,
                    self.explicate_pred(
                        result, goto_body, goto_orelse, basic_blocks, breakto
                    ),
                    basic_blocks,
                    breakto,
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
        breakto: Optional[Promise[list[stmt]]],
    ) -> Promise[list[stmt]]:
        match value:
            case Call(func, args):
                return Promise(lambda: [TailCall(func, args)])
            case IfExp(test, body, orelse):
                body = self.explicate_tail(body, basic_blocks, breakto)
                orelse = self.explicate_tail(orelse, basic_blocks, breakto)
                return self.explicate_pred(
                    test, body, orelse, basic_blocks, breakto
                )
            case Begin(body, result):
                return self.explicate_stmts(
                    body,
                    self.explicate_tail(result, basic_blocks, breakto),
                    basic_blocks,
                    breakto,
                )
            case _:
                return Promise(lambda: [Return(value)])

    def explicate_stmt(
        self,
        s: stmt,
        cont: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]],
        breakto: Optional[Promise[list[stmt]]],
    ) -> Promise[list[stmt]]:
        match s:
            case Expr(value):
                return self.explicate_effect(
                    value, cont, basic_blocks, breakto
                )
            case Assign([target], value):
                return self.explicate_assign(
                    value, target, cont, basic_blocks, breakto
                )
            case Return(value):
                if value is None:
                    value = Constant(0)
                return self.explicate_tail(value, basic_blocks, breakto)
            case If(test, body, orelse):
                goto = self.create_block(cont, basic_blocks)
                return self.explicate_pred(
                    test,
                    self.explicate_stmts(body, goto, basic_blocks, breakto),
                    self.explicate_stmts(orelse, goto, basic_blocks, breakto),
                    basic_blocks,
                    breakto,
                )
            case While(test, body, orelse):
                label = label_name(generate_name('block'))
                start = Promise[list[stmt]](lambda: [Goto(label)])
                goto = self.create_block(cont, basic_blocks)
                basic_blocks[label] = self.explicate_pred(
                    test,
                    self.explicate_stmts(body, start, basic_blocks, goto),
                    self.explicate_stmts(orelse, goto, basic_blocks, breakto),
                    basic_blocks,
                    breakto,
                ).force()
                return start
            case Break():
                assert breakto is not None
                return breakto
            case Collect():
                return Promise(lambda: [s, *cont.force()])
            case Return(value):
                if value is None:
                    value = Constant(0)
                return self.explicate_tail(value, basic_blocks, breakto)
            case _:
                raise ValueError(
                    f"explicate_stmt: unexpected {repr(s)}"
                )

    def explicate_stmts(
        self,
        ss: list[stmt],
        cont: Promise[list[stmt]],
        basic_blocks: dict[str, list[stmt]],
        breakto: Optional[Promise[list[stmt]]],
    ) -> Promise[list[stmt]]:
        body = cont
        for s in reversed(ss):
            body = self.explicate_stmt(s, body, basic_blocks, breakto)
        return body

    def explicate_function(self, f: FunctionDef) -> CFunctionDef:
        basic_blocks = {}
        basic_blocks[label_name(f'{f.name}_start')] = self.explicate_stmts(
            f.body, Promise(lambda: [Return(Constant(0))]), basic_blocks, None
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
                raise ValueError(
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
                raise ValueError(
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
                raise ValueError(
                    f"select_cmp: unexpected {repr(op)}"
                )

    def select_call(self, id: str, args: list[expr]) -> list[instr]:
        EXTERNALS = {
            'input_int': 'read_int',
            'print': 'print_int',
            'exit': 'exit',
        }
        if id == 'exit' and len(args) == 0:
            args = [Constant(255)]
        match id, args:
            case 'arity', [arg]:
                MASK = ((1 << 5) - 1) << 57
                return [
                    Instr('movq', [self.select_arg(arg), Reg('r11')]),
                    Instr('movq', [Deref('r11', 0), Reg('rax')]),
                    Instr('andq', [Immediate(MASK), Reg('rax')]),
                    Instr('sarq', [Immediate(57), Reg('rax')]),
                ]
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
            case 'any_load_unsafe', [value, slice]:
                return [
                    Instr('movq', [Immediate(-8), Reg('r11')]),
                    Instr('andq', [self.select_arg(value), Reg('r11')]),
                    Instr('movq', [self.select_arg(slice), Reg('rax')]),
                    Instr('addq', [Immediate(1), Reg('rax')]),
                    Instr('imulq', [Immediate(8), Reg('rax')]),
                    Instr('addq', [Reg('rax'), Reg('r11')]),
                    Instr('movq', [Deref('r11', 0), Reg('rax')]),
                ]
            case 'any_len', [arg]:
                MASK = ((1 << 6) - 1) << 1
                return [
                    Instr('movq', [Immediate(-8), Reg('r11')]),
                    Instr('andq', [self.select_arg(arg), Reg('r11')]),
                    Instr('movq', [Deref('r11', 0), Reg('r11')]),
                    Instr('andq', [Immediate(MASK), Reg('r11')]),
                    Instr('sarq', [Immediate(1), Reg('r11')]),
                    Instr('movq', [Reg('r11'), Reg('rax')]),
                ]
            case 'make_any', [value, Constant(int(tag))]:
                return [
                    Instr('movq', [self.select_arg(value), Reg('rax')]),
                    Instr('salq', [Immediate(3), Reg('rax')]),
                    Instr('orq', [Immediate(tag), Reg('rax')]),
                ] if tag in [tagof(IntType()), tagof(BoolType())] else [
                    Instr('movq', [self.select_arg(value), Reg('rax')]),
                    Instr('orq', [Immediate(tag), Reg('rax')]),
                ]
            case _ if id in EXTERNALS:
                func = EXTERNALS[id]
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

    def select_tag_tuple(
        self, length: int, types: list[Type], arity: int = 0
    ) -> int:
        tag = 1
        tag |= length << 1
        for i, ty in enumerate(types, 7):
            tag |= int(not isinstance(ty, UNBOXED_TYPES)) << i
        tag |= arity << 57
        return tag & ((1 << 63) - 1)

    def select_tag_array(self, length: int, ty: Type) -> int:
        tag = 1
        tag |= int(not isinstance(ty, UNBOXED_TYPES)) << 1
        tag |= length << 2
        tag |= 1 << 62
        return tag & ((1 << 63) - 1)

    def select_alloc(self, size: int, tag: int) -> list[instr]:
        return [
            Instr('movq', [Global('free_ptr'), Reg('r11')]),
            Instr('addq', [Immediate(size), Global('free_ptr')]),
            Instr('movq', [Immediate(tag), Deref('r11', 0)]),
            Instr('movq', [Reg('r11'), Reg('rax')]),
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
                return self.select_alloc(
                    length * 8 + 8, self.select_tag_tuple(length, types)
                )
            case AllocateArray(length, ty):
                return self.select_alloc(
                    length * 8 + 8, self.select_tag_array(length, ty)
                )
            case AllocateClosure(length, TupleType(types), arity):
                return self.select_alloc(
                    length * 8 + 8, self.select_tag_tuple(length, types, arity)
                )
            case FunRef(name):
                return [
                    Instr('leaq', [Global(name), Reg('rax')])
                ]
            case Uninitialized(_):
                return [
                    Instr('movq', [Immediate(0), Reg('rax')])
                ]
            case UncheckedCast(value, _):
                return self.select_exp(value)
            case TagOf(value):
                return [
                    Instr('movq', [self.select_arg(value), Reg('rax')]),
                    Instr('andq', [Immediate(7), Reg('rax')]),
                ]
            case ValueOf(value, (IntType() | BoolType())):
                return [
                    Instr('movq', [self.select_arg(value), Reg('rax')]),
                    Instr('sarq', [Immediate(3), Reg('rax')]),
                ]
            case ValueOf(value):
                return [
                    Instr('movq', [Immediate(-8), Reg('rax')]),
                    Instr('andq', [self.select_arg(value), Reg('rax')]),
                ]
            case _:
                raise ValueError(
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
                raise ValueError(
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
        p_ = X86Program({
            l: instrs
            for f in p.defs if isinstance(f, X86FunctionDef)
            for l, instrs in self
            .prelude_and_conclusion_function(f)
            .body.items()
        })
        if FLAGS['remove_jumps']:
            print("## prelude_and_conclusion\n", file=sys.stderr)
            print(p_, file=sys.stderr)
            p_ = self.remove_jumps(p_)
            print("## remove_jumps\n", file=sys.stderr)
        return p_
