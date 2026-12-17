// Expression DAG (hash-consed), parser, symbolic differentiation, program
// building, and compile-time structure detection.
// Literal translation of fortran/sf_graph.f90 (branch experimental-fortran).
#include "sf_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "sf_model.hpp"

namespace {

// Fortran TRIM: drop trailing blanks only.
std::string sf_trim(const std::string &s) {
    size_t end = s.find_last_not_of(' ');
    if (end == std::string::npos) return std::string();
    return s.substr(0, end + 1);
}

std::string itoa(int n) { return std::to_string(n); }

// Fortran list-directed output of a real(8), as gfortran formats it
// (`write(s, *) v`): fixed notation for decimal exponents in [-1, 16]
// with 17 significant digits, E notation (3-digit exponent) otherwise.
std::string fortran_real_str(double v) {
    if (v == 0.0) return std::signbit(v) ? "-0.0000000000000000" : "0.0000000000000000";
    char tmp[64];
    std::snprintf(tmp, sizeof tmp, "%.16e", v);
    const char *ep = std::strchr(tmp, 'e');
    int exp10 = ep ? std::atoi(ep + 1) : 0;
    char out[96];
    if (exp10 >= -1 && exp10 <= 16) {
        int dec = std::max(0, 16 - exp10);
        std::snprintf(out, sizeof out, "%.*f", dec, v);
        if (dec == 0) std::strcat(out, ".");
    } else {
        std::snprintf(out, sizeof out, "%.16E", v);
        char *e = std::strchr(out, 'E');
        int ex = std::atoi(e + 1);
        std::snprintf(e, sizeof out - (size_t)(e - out), "E%+03d", ex);
    }
    return std::string(out);
}

bool const_eq(double x, double y) {
    if (x == 0.0 && y == 0.0) return true;
    uint64_t bx, by;
    std::memcpy(&bx, &x, sizeof bx);
    std::memcpy(&by, &y, sizeof by);
    return bx == by;
}

// memo helpers (open lists, 0-based)
void memo_put(std::vector<int> &keys, std::vector<int> &vals, int &n, int key, int val) {
    for (int i = 0; i < n; ++i) {
        if (keys[i] == key) {
            vals[i] = val;
            return;
        }
    }
    if (keys.empty()) {
        keys.resize(16);
        vals.resize(16);
    } else if (n >= (int)keys.size()) {
        keys.resize(2 * keys.size());
        vals.resize(2 * vals.size());
    }
    keys[n] = key;
    vals[n] = val;
    ++n;
}

bool memo_get(const std::vector<int> &keys, const std::vector<int> &vals, int n, int key,
              int &val) {
    val = 0;
    if (keys.empty()) return false;
    for (int i = 0; i < n; ++i) {
        if (keys[i] == key) {
            val = vals[i];
            return true;
        }
    }
    return false;
}

void graph_grow(SfGraphT &g) {
    int ncap = std::max(1, 2 * g.cap);
    g.kind.resize(ncap + 1);
    g.sub.resize(ncap + 1);
    g.a.resize(ncap + 1);
    g.b.resize(ncap + 1);
    g.c.resize(ncap + 1);
    g.konst.resize(ncap + 1);
    g.cap = ncap;
}

int graph_un_deriv(SfGraphT &g, int op, int a, int f) {
    int one = graph_const(g, 1.0);
    int id, tmp;
    double kk;
    switch (op) {
        case UN_NEG: id = graph_const(g, -1.0); break;
        case UN_SQRT:
            tmp = graph_bin(g, BIN_MUL, graph_const(g, 2.0), f);
            id = graph_bin(g, BIN_DIV, one, tmp);
            break;
        case UN_EXP: id = f; break;
        case UN_LOG: id = graph_bin(g, BIN_DIV, one, a); break;
        case UN_SIN: id = graph_un(g, UN_COS, a); break;
        case UN_COS: id = graph_neg(g, graph_un(g, UN_SIN, a)); break;
        case UN_TAN:
            tmp = graph_powi(g, graph_un(g, UN_COS, a), 2);
            id = graph_bin(g, BIN_DIV, one, tmp);
            break;
        case UN_TANH:
            tmp = graph_powi(g, f, 2);
            id = graph_bin(g, BIN_SUB, one, tmp);
            break;
        case UN_SINH: id = graph_un(g, UN_COSH, a); break;
        case UN_COSH: id = graph_un(g, UN_SINH, a); break;
        case UN_ATAN:
            tmp = graph_bin(g, BIN_ADD, one, graph_powi(g, a, 2));
            id = graph_bin(g, BIN_DIV, one, tmp);
            break;
        case UN_ASIN:
        case UN_ACOS:
            tmp = graph_bin(g, BIN_SUB, one, graph_powi(g, a, 2));
            tmp = graph_bin(g, BIN_DIV, one, graph_un(g, UN_SQRT, tmp));
            if (op == UN_ASIN) {
                id = tmp;
            } else {
                id = graph_neg(g, tmp);
            }
            break;
        case UN_ABS: id = graph_un(g, UN_SIGN, a); break;
        case UN_SIGN:
        case UN_STEP: id = graph_const(g, 0.0); break;
        case UN_WRAP: id = one; break;
        case UN_ERF:
        case UN_ERFC:
            if (op == UN_ERF) {
                kk = 2.0 / std::sqrt(PI_CONST);
            } else {
                kk = -2.0 / std::sqrt(PI_CONST);
            }
            tmp = graph_un(g, UN_EXP, graph_neg(g, graph_powi(g, a, 2)));
            id = graph_bin(g, BIN_MUL, graph_const(g, kk), tmp);
            break;
        default: id = graph_const(g, 0.0); break;
    }
    return id;
}

int graph_special_deriv(SfGraphT &g, int op, int a, int b, int da, int db, int f) {
    int b2 = graph_powi(g, b, 2);
    int id;
    if (op == BIN_ATAN2) {
        int num = graph_bin(g, BIN_SUB, graph_bin(g, BIN_MUL, b, da),
                            graph_bin(g, BIN_MUL, a, db));
        int den = graph_bin(g, BIN_ADD, graph_powi(g, a, 2), b2);
        id = graph_bin(g, BIN_DIV, num, den);
    } else {
        int slope = graph_bin(g, BIN_MUL, graph_const(g, -2.0 / std::sqrt(PI_CONST)),
                              graph_un(g, UN_EXP, graph_bin(g, BIN_SUB, a, b2)));
        id = graph_bin(g, BIN_ADD, graph_bin(g, BIN_MUL, f, da),
                       graph_bin(g, BIN_MUL, slope, db));
    }
    return id;
}

int graph_bin_deriv(SfGraphT &g, int op, int a, int b, int da, int db, int f) {
    int id, tmp, x, y, s, d;
    if (op == BIN_LT || op == BIN_LE) {
        id = graph_const(g, 0.0);
        return id;
    } else if (op == BIN_ADD) {
        id = graph_bin(g, BIN_ADD, da, db);
        return id;
    } else if (op == BIN_SUB) {
        id = graph_bin(g, BIN_SUB, da, db);
        return id;
    } else if (op == BIN_MUL || op == BIN_MULZ) {
        id = graph_bin(g, BIN_ADD, graph_bin(g, BIN_MUL, da, b), graph_bin(g, BIN_MUL, a, db));
        return id;
    } else if (op == BIN_DIV) {
        tmp = graph_bin(g, BIN_MULZ, f, db);
        id = graph_bin(g, BIN_DIV, graph_bin(g, BIN_SUB, da, tmp), b);
        return id;
    } else if (op == BIN_POW) {
        if (graph_is_konst(g, db) && graph_konst(g, db) == 0.0) {
            x = graph_const(g, 0.0);
        } else {
            x = graph_bin(g, BIN_MUL, db, graph_un(g, UN_LOG, a));
        }
        if (graph_is_konst(g, da) && graph_konst(g, da) == 0.0) {
            y = graph_const(g, 0.0);
        } else {
            y = graph_bin(g, BIN_DIV, graph_bin(g, BIN_MUL, b, da), a);
        }
        id = graph_bin(g, BIN_MULZ, f, graph_bin(g, BIN_ADD, x, y));
        return id;
    } else if (op == BIN_ATAN2 || op == BIN_EXPWERFC) {
        id = graph_special_deriv(g, op, a, b, da, db, f);
        return id;
    } else if (op == BIN_MAX || op == BIN_MIN) {
        if (op == BIN_MAX) {
            d = graph_bin(g, BIN_SUB, a, b);
        } else {
            d = graph_bin(g, BIN_SUB, b, a);
        }
        s = graph_un(g, UN_STEP, d);
        x = graph_bin(g, BIN_MUL, s, da);
        y = graph_bin(g, BIN_MUL, graph_bin(g, BIN_SUB, graph_const(g, 1.0), s), db);
        id = graph_bin(g, BIN_ADD, x, y);
        return id;
    }
    return graph_const(g, 0.0);
}

// -------- lexing / parser helpers --------

bool is_alpha_ch(char ch) {
    int code = (unsigned char)ch;
    return (code >= 'A' && code <= 'Z') || (code >= 'a' && code <= 'z') || ch == '_' ||
           code >= 128;
}

bool is_alnum_ch(char ch) { return is_alpha_ch(ch) || (ch >= '0' && ch <= '9'); }

int tok_kind(const SfParser &p) { return p.pos >= p.ntok ? 0 : p.tkind[p.pos]; }

bool peek_op(const SfParser &p, char ch) {
    return p.pos < p.ntok && p.tkind[p.pos] == TOK_OP && p.tch[p.pos] == ch;
}

bool eat_op(SfParser &p, char ch) {
    bool r = peek_op(p, ch);
    if (r) ++p.pos;
    return r;
}

std::string found_str(const SfParser &p) {
    if (p.pos >= p.ntok) return "end of expression";
    if (p.tkind[p.pos] == TOK_NUM) return fortran_real_str(p.tval[p.pos]);
    if (p.tkind[p.pos] == TOK_NAME) return "'" + sf_trim(p.tname[p.pos]) + "'";
    if (p.tkind[p.pos] == TOK_CMP) return "comparison";
    return "'" + std::string(1, p.tch[p.pos]) + "'";
}

void expect_op(SfParser &p, char ch) {
    if (!eat_op(p, ch)) {
        parser_fail(p, "expected '" + std::string(1, ch) + "', found " + sf_trim(found_str(p)));
    }
}

int func_un_code(const std::string &name) {
    const std::string n = sf_trim(name);
    int code = 0;
    if (n == "exp") code = UN_EXP;
    else if (n == "log" || n == "ln") code = UN_LOG;
    else if (n == "sqrt") code = UN_SQRT;
    else if (n == "sin") code = UN_SIN;
    else if (n == "cos") code = UN_COS;
    else if (n == "tan") code = UN_TAN;
    else if (n == "tanh") code = UN_TANH;
    else if (n == "sinh") code = UN_SINH;
    else if (n == "cosh") code = UN_COSH;
    else if (n == "atan" || n == "arctan") code = UN_ATAN;
    else if (n == "asin" || n == "arcsin") code = UN_ASIN;
    else if (n == "acos" || n == "arccos") code = UN_ACOS;
    else if (n == "abs") code = UN_ABS;
    else if (n == "sign") code = UN_SIGN;
    else if (n == "erf") code = UN_ERF;
    else if (n == "erfc") code = UN_ERFC;
    else if (n == "step") code = UN_STEP;
    else if (n == "wrap") code = UN_WRAP;
    return code;
}

int func_bin_code(const std::string &name) {
    const std::string n = sf_trim(name);
    int code = 0;
    if (n == "max") code = BIN_MAX;
    else if (n == "min") code = BIN_MIN;
    else if (n == "pow") code = BIN_POW;
    else if (n == "atan2") code = BIN_ATAN2;
    else if (n == "expwerfc") code = BIN_EXPWERFC;
    return code;
}

bool is_special_name(const std::string &name) {
    return func_un_code(name) != 0 || func_bin_code(name) != 0 || sf_trim(name) == "where" ||
           sf_trim(name) == "clip";
}

// -------- parser (mutually recursive) --------

int parser_call(SfParser &p, const std::string &name) {
    int id = 0;
    expect_op(p, '(');
    if (p.failed) return id;
    std::vector<int> args;
    args.push_back(parser_expression(p));
    if (p.failed) return id;
    while (eat_op(p, ',')) {
        if ((int)args.size() + 1 > 64) {
            parser_fail(p, "too many arguments");
            return id;
        }
        args.push_back(parser_expression(p));
        if (p.failed) return id;
    }
    expect_op(p, ')');
    if (p.failed) return id;
    int nmark = (int)args.size();
    if (sf_trim(name) == "where" || sf_trim(name) == "clip") {
        if (nmark != 3) {
            parser_fail(p, sf_trim(name) + " takes 3 arguments, got " + itoa(nmark));
            return id;
        }
        if (sf_trim(name) == "where") {
            id = graph_select(*p.g, args[0], args[1], args[2]);
        } else {
            id = graph_bin(*p.g, BIN_MIN, graph_bin(*p.g, BIN_MAX, args[0], args[1]), args[2]);
        }
        return id;
    }
    int bcode = func_bin_code(name);
    if (bcode != 0) {
        if (nmark != 2) {
            parser_fail(p, sf_trim(name) + " takes 2 arguments, got " + itoa(nmark));
            return id;
        }
        id = graph_bin(*p.g, bcode, args[0], args[1]);
        return id;
    }
    int ucode = func_un_code(name);
    if (ucode == 0) {
        parser_fail(p, "unknown function '" + sf_trim(name) + "'");
        return id;
    }
    if (nmark != 1) {
        parser_fail(p, sf_trim(name) + " takes 1 argument, got " + itoa(nmark));
        return id;
    }
    id = graph_un(*p.g, ucode, args[0]);
    return id;
}

int parser_atom(SfParser &p) {
    int id = 0;
    if (p.pos >= p.ntok) {
        parser_fail(p, "expected a value, found " + sf_trim(found_str(p)));
        return id;
    }
    if (p.tkind[p.pos] == TOK_NUM) {
        id = graph_const(*p.g, p.tval[p.pos]);
        ++p.pos;
        return id;
    }
    if (peek_op(p, '(')) {
        ++p.pos;
        id = parser_expression(p);
        if (p.failed) return id;
        expect_op(p, ')');
        return id;
    }
    if (p.tkind[p.pos] == TOK_NAME) {
        std::string name = p.tname[p.pos];
        ++p.pos;
        if (peek_op(p, '(')) return parser_call(p, name);
        bool found = false;
        int j = -1;
        for (int i = 1; i <= p.nvars; ++i) {
            if (sf_trim(p.vars[i]) == sf_trim(name)) {
                j = i - 1;
                found = true;
                break;
            }
        }
        if (found) return graph_add(*p.g, OP_VAR, j, 0, 0, 0, 0.0);
        if (sf_trim(name) == "pi") {
            found = false;
            for (int i = 1; i <= p.nparams; ++i) {
                if (sf_trim(p.params[i]) == "pi") {
                    found = true;
                    break;
                }
            }
            if (!found) return graph_const(*p.g, PI_CONST);
        }
        found = false;
        j = -1;
        for (int i = 1; i <= p.nparams; ++i) {
            if (sf_trim(p.params[i]) == sf_trim(name)) {
                j = i - 1;
                found = true;
                break;
            }
        }
        if (!found) {
            if (is_special_name(name)) {
                parser_fail(p, sf_trim(name) + " is a function: write " + sf_trim(name) + "(...)");
                return id;
            }
            if (p.fixed) {
                parser_fail(p, "unknown name '" + sf_trim(name) + "'");
                return id;
            }
            if (p.nparams >= p.pcap) {
                parser_fail(p, "too many parameters");
                return id;
            }
            ++p.nparams;
            p.params[p.nparams] = name;
            j = p.nparams - 1;
        }
        return graph_add(*p.g, OP_PARAM, j, 0, 0, 0, 0.0);
    }
    parser_fail(p, "expected a value, found " + sf_trim(found_str(p)));
    return id;
}

int parser_arith(SfParser &p, int minimum) {
    int left;
    if (eat_op(p, '-')) {
        left = graph_neg(*p.g, parser_arith(p, 2));
        if (p.failed) return left;
    } else if (eat_op(p, '+')) {
        left = parser_arith(p, 2);
        if (p.failed) return left;
    } else {
        left = parser_atom(p);
        if (p.failed) return left;
    }
    for (;;) {
        if (p.pos >= p.ntok || p.tkind[p.pos] != TOK_OP) break;
        char ch = p.tch[p.pos];
        int op, prec;
        switch (ch) {
            case '+': op = BIN_ADD; prec = 0; break;
            case '-': op = BIN_SUB; prec = 0; break;
            case '*': op = BIN_MUL; prec = 1; break;
            case '/': op = BIN_DIV; prec = 1; break;
            case '^': op = BIN_POW; prec = 2; break;
            default: return left;
        }
        if (prec < minimum) break;
        ++p.pos;
        int right;
        if (op == BIN_POW) {
            right = parser_arith(p, prec);
        } else {
            right = parser_arith(p, prec + 1);
        }
        if (p.failed) return left;
        left = graph_bin(*p.g, op, left, right);
    }
    return left;
}

// -------- program-structure detection --------

int prog_param(const SfProgram &prog, int r) {
    int v = -1;
    if (r >= 1 && r <= prog.nops && prog.kind[r] == OP_PARAM) v = prog.sub[r];
    return v;
}

int prog_neg_inner(const SfProgram &prog, int r) {
    int v = -1;
    if (r >= 1 && r <= prog.nops && prog.kind[r] == OP_UN && prog.sub[r] == UN_NEG) {
        v = prog.a[r];
    }
    return v;
}

void unneg_prog(const SfProgram &prog, int &r, bool &neg) {
    neg = false;
    for (;;) {
        int inner = prog_neg_inner(prog, r);
        if (inner < 0) break;
        r = inner;
        neg = !neg;
    }
}

bool prog_param_signed(const SfProgram &prog, int r, int &idx, bool &neg) {
    int rr = r;
    bool ng;
    unneg_prog(prog, rr, ng);
    neg = ng;
    idx = prog_param(prog, rr);
    return idx >= 0;
}

bool prog_is_var0(const SfProgram &prog, int r) {
    return r >= 1 && r <= prog.nops && prog.kind[r] == OP_VAR && prog.sub[r] == 0;
}

bool prog_var_signed(const SfProgram &prog, int r, int &idx, bool &neg);

void spec_collect(const SfProgram &prog, int r, std::vector<int> &leaves, int &nleaf,
                  int &budget, bool &ok) {
    if (!ok) return;
    if (budget == 0) {
        ok = false;
        return;
    }
    --budget;
    if (r < 1 || r > prog.nops) {
        ok = false;
        return;
    }
    if (prog.kind[r] == OP_BIN && (prog.sub[r] == BIN_ADD || prog.sub[r] == BIN_SUB)) {
        spec_collect(prog, prog.a[r], leaves, nleaf, budget, ok);
        if (ok) spec_collect(prog, prog.b[r], leaves, nleaf, budget, ok);
    } else {
        if (nleaf < (int)leaves.size()) {
            leaves[nleaf] = r;
            ++nleaf;
        } else {
            ok = false;
        }
    }
}

bool spec_product_arg(const SfProgram &prog, int arg, int &slot, int &var, bool &negative) {
    bool ok = false;
    slot = -1;
    var = -1;
    negative = false;
    int prod = arg;
    bool outer;
    unneg_prog(prog, prod, outer);
    if (prod < 1 || prod > prog.nops) return ok;
    if (prog.kind[prod] != OP_BIN || prog.sub[prod] != BIN_MUL) return ok;
    int a1 = prog.a[prod];
    int b1 = prog.b[prod];
    int s1, v1, s2, v2;
    bool n1, n2, n3, n4;
    if (prog_param_signed(prog, a1, s1, n1)) {
        if (prog_var_signed(prog, b1, v1, n3)) {
            slot = s1;
            var = v1;
            negative = (outer != n1) != n3;
            ok = true;
            return ok;
        }
    }
    if (prog_param_signed(prog, b1, s2, n2)) {
        if (prog_var_signed(prog, a1, v2, n4)) {
            slot = s2;
            var = v2;
            negative = (outer != n2) != n4;
            ok = true;
            return ok;
        }
    }
    return ok;
}

bool prog_var_signed(const SfProgram &prog, int r, int &idx, bool &neg) {
    int rr = r;
    bool ng;
    unneg_prog(prog, rr, ng);
    neg = ng;
    idx = -1;
    if (rr >= 1 && rr <= prog.nops && prog.kind[rr] == OP_VAR) idx = prog.sub[rr];
    return idx >= 0;
}

bool spec_carrier(const SfProgram &prog, int reg, int amp_in, int &slot, int &var, bool &is_sin);

// leaf_kind: 0 none, 1 offset(param in leaf_param), 2 term
bool spec_parse_leaf(const SfProgram &prog, int reg, int &leaf_kind, int &leaf_param,
                     int &leaf_amp, int &leaf_slot, int &leaf_var, bool &leaf_sin) {
    bool ok = false;
    leaf_kind = 0;
    leaf_param = -1;
    leaf_amp = -1;
    leaf_slot = -1;
    leaf_var = -1;
    leaf_sin = false;
    int r = reg;
    bool ng;
    unneg_prog(prog, r, ng);
    if (r < 1 || r > prog.nops) return ok;
    if (prog.kind[r] == OP_PARAM) {
        leaf_kind = 1;
        leaf_param = prog.sub[r];
        ok = true;
        return ok;
    }
    if (prog.kind[r] == OP_UN && (prog.sub[r] == UN_SIN || prog.sub[r] == UN_EXP)) {
        leaf_amp = -1;
        if (spec_carrier(prog, r, leaf_amp, leaf_slot, leaf_var, leaf_sin)) {
            leaf_kind = 2;
            ok = true;
        }
        return ok;
    }
    if (prog.kind[r] == OP_BIN && prog.sub[r] == BIN_MUL) {
        int a1 = prog.a[r];
        int b1 = prog.b[r];
        for (int amp = 1; amp <= 2; ++amp) {
            int slot;
            bool neg;
            if (amp == 1) {
                if (prog_param_signed(prog, a1, slot, neg)) {
                    if (spec_carrier(prog, b1, slot, leaf_slot, leaf_var, leaf_sin)) {
                        leaf_kind = 2;
                        leaf_amp = slot;
                        ok = true;
                        return ok;
                    }
                }
            } else {
                if (prog_param_signed(prog, b1, slot, neg)) {
                    if (spec_carrier(prog, a1, slot, leaf_slot, leaf_var, leaf_sin)) {
                        leaf_kind = 2;
                        leaf_amp = slot;
                        ok = true;
                        return ok;
                    }
                }
            }
        }
        return ok;
    }
    int var = 0;
    bool negative = false;
    (void)var;
    (void)negative;
    return ok;
}

bool spec_carrier(const SfProgram &prog, int reg, int amp_in, int &slot, int &var,
                  bool &is_sin) {
    bool ok = false;
    slot = -1;
    var = -1;
    is_sin = false;
    (void)amp_in;
    if (reg < 1 || reg > prog.nops) return ok;
    if (prog.kind[reg] != OP_UN) return ok;
    if (prog.sub[reg] == UN_SIN) {
        is_sin = true;
    } else if (prog.sub[reg] == UN_EXP) {
        is_sin = false;
    } else {
        return ok;
    }
    bool negative;
    if (!spec_product_arg(prog, prog.a[reg], slot, var, negative)) return ok;
    if (!is_sin && !negative) return ok;
    ok = true;
    return ok;
}

void prog_flatten(const SfProgram &prog, int r, int bop, std::vector<int> &leaves,
                  int &nleaf) {
    if (r < 1 || r > prog.nops) return;
    if (prog.kind[r] == OP_BIN && prog.sub[r] == bop) {
        prog_flatten(prog, prog.a[r], bop, leaves, nleaf);
        prog_flatten(prog, prog.b[r], bop, leaves, nleaf);
    } else {
        if (nleaf < (int)leaves.size()) {
            leaves[nleaf] = r;
            ++nleaf;
        }
    }
}

bool prog_konst_is(const SfProgram &prog, int r, double val) {
    return r >= 1 && r <= prog.nops && prog.kind[r] == OP_CONST && prog.konst[r] == val;
}

int prog_neg_param(const SfProgram &prog, int r) {
    int v = -1;
    if (r >= 1 && r <= prog.nops && prog.kind[r] == OP_UN && prog.sub[r] == UN_NEG) {
        v = prog_param(prog, prog.a[r]);
    }
    return v;
}

int prog_diff_centre(const SfProgram &prog, int r) {
    int v = -1;
    if (r < 1 || r > prog.nops) return v;
    if (prog.kind[r] == OP_BIN && prog.sub[r] == BIN_ADD) {
        if (prog_is_var0(prog, prog.b[r])) {
            v = prog_neg_param(prog, prog.a[r]);
            return v;
        }
        if (prog_is_var0(prog, prog.a[r])) {
            v = prog_neg_param(prog, prog.b[r]);
            return v;
        }
    }
    return v;
}

int prog_pow2_centre(const SfProgram &prog, int r) {
    int v = -1;
    if (r >= 1 && r <= prog.nops && prog.kind[r] == OP_POWI && prog.sub[r] == 2) {
        v = prog_diff_centre(prog, prog.a[r]);
    }
    return v;
}

bool prog_mul_const(const SfProgram &prog, int r, double &kval, int &other) {
    bool ok = false;
    kval = 0.0;
    other = -1;
    if (r < 1 || r > prog.nops) return ok;
    if (prog.kind[r] != OP_BIN || prog.sub[r] != BIN_MUL) return ok;
    if (prog.kind[prog.a[r]] == OP_CONST) {
        kval = prog.konst[prog.a[r]];
        other = prog.b[r];
        ok = true;
        return ok;
    }
    if (prog.kind[prog.b[r]] == OP_CONST) {
        kval = prog.konst[prog.b[r]];
        other = prog.a[r];
        ok = true;
        return ok;
    }
    return ok;
}

bool prog_quad(const SfProgram &prog, int r, int &centre, int &width, double &alpha) {
    bool ok = false;
    centre = -1;
    width = -1;
    alpha = 0.0;
    if (r < 1 || r > prog.nops) return ok;
    if (prog.kind[r] != OP_BIN || prog.sub[r] != BIN_DIV) return ok;
    int den = prog.b[r];
    if (den < 1 || den > prog.nops) return ok;
    if (prog.kind[den] != OP_POWI || prog.sub[den] != 2) return ok;
    int w = prog_param(prog, prog.a[den]);
    if (w < 0) return ok;
    int c2 = prog_pow2_centre(prog, prog.a[r]);
    if (c2 >= 0) {
        centre = c2;
        width = w;
        alpha = 1.0;
        ok = true;
        return ok;
    }
    double kval;
    int core;
    if (prog_mul_const(prog, prog.a[r], kval, core)) {
        c2 = prog_pow2_centre(prog, core);
        if (c2 >= 0) {
            centre = c2;
            width = w;
            alpha = kval;
            ok = true;
            return ok;
        }
    }
    return ok;
}

bool prog_lorentz(const SfProgram &prog, int r, int &amp, int &centre, int &width,
                  double &alpha) {
    bool ok = false;
    amp = -1;
    centre = -1;
    width = -1;
    alpha = 0.0;
    if (r < 1 || r > prog.nops) return ok;
    if (prog.kind[r] != OP_BIN || prog.sub[r] != BIN_DIV) return ok;
    int den = prog.b[r];
    if (den < 1 || den > prog.nops || prog.kind[den] != OP_BIN || prog.sub[den] != BIN_ADD)
        return ok;
    int q;
    if (prog_konst_is(prog, prog.a[den], 1.0)) {
        q = prog.b[den];
    } else if (prog_konst_is(prog, prog.b[den], 1.0)) {
        q = prog.a[den];
    } else {
        return ok;
    }
    if (!prog_quad(prog, q, centre, width, alpha)) return ok;
    if (!(alpha > 0.0 && is_finite(alpha))) return ok;
    amp = prog_param(prog, prog.a[r]);
    ok = amp >= 0;
    return ok;
}

bool prog_gauss(const SfProgram &prog, int r, int &amp, int &centre, int &width,
                double &alpha) {
    bool ok = false;
    amp = -1;
    centre = -1;
    width = -1;
    alpha = 0.0;
    std::vector<int> f(16);
    int nf = 0;
    prog_flatten(prog, r, BIN_MUL, f, nf);
    if (nf != 2) return ok;
    int other = -1;
    for (int i = 0; i < nf; ++i) {
        if (prog_param(prog, f[i]) >= 0 && amp < 0) {
            amp = prog_param(prog, f[i]);
        } else if (other < 0) {
            other = f[i];
        }
    }
    if (amp < 0 || other < 0) return ok;
    int e = other;
    if (prog.kind[e] != OP_UN || prog.sub[e] != UN_EXP) return ok;
    if (!prog_quad(prog, prog.a[e], centre, width, alpha)) return ok;
    ok = alpha < 0.0 && is_finite(alpha);
    return ok;
}

int prog_lin_param(const SfProgram &prog, int r) {
    int v = -1;
    if (r < 1 || r > prog.nops) return v;
    if (prog.kind[r] != OP_BIN || prog.sub[r] != BIN_MUL) return v;
    if (prog_is_var0(prog, prog.a[r])) {
        v = prog_param(prog, prog.b[r]);
        return v;
    }
    if (prog_is_var0(prog, prog.b[r])) {
        v = prog_param(prog, prog.a[r]);
        return v;
    }
    return v;
}

int prog_quad_param(const SfProgram &prog, int r) {
    int v = -1;
    if (r < 1 || r > prog.nops) return v;
    if (prog.kind[r] != OP_BIN || prog.sub[r] != BIN_MUL) return v;
    bool x2a = prog.kind[prog.a[r]] == OP_POWI && prog.sub[prog.a[r]] == 2 &&
               prog_is_var0(prog, prog.a[prog.a[r]]);
    bool x2b = prog.kind[prog.b[r]] == OP_POWI && prog.sub[prog.b[r]] == 2 &&
               prog_is_var0(prog, prog.a[prog.b[r]]);
    if (x2a) {
        v = prog_param(prog, prog.b[r]);
        return v;
    }
    if (x2b) {
        v = prog_param(prog, prog.a[r]);
        return v;
    }
    return v;
}

int prog_cos_mod(const SfProgram &prog, int r) {
    int v = -1;
    if (r >= 1 && r <= prog.nops && prog.kind[r] == OP_UN && prog.sub[r] == UN_COS) {
        v = prog_lin_param(prog, prog.a[r]);
    }
    return v;
}

int prog_sin_arg(const SfProgram &prog, int r) {
    int v = -1;
    if (r >= 1 && r <= prog.nops && prog.kind[r] == OP_UN && prog.sub[r] == UN_SIN) {
        v = prog.a[r];
    }
    return v;
}

bool prog_cos_term(const SfProgram &prog, int r, int &depth, int &modu) {
    bool ok = false;
    depth = -1;
    modu = -1;
    std::vector<int> f(16);
    int nf = 0;
    prog_flatten(prog, r, BIN_MUL, f, nf);
    if (nf != 2) return ok;
    for (int i = 0; i < nf; ++i) {
        int p = prog_param(prog, f[i]);
        if (p >= 0 && depth < 0) depth = p;
        p = prog_cos_mod(prog, f[i]);
        if (p >= 0 && modu < 0) modu = p;
    }
    ok = depth >= 0 && modu >= 0;
    return ok;
}

bool roles_distinct(const std::array<int, 5> &roles, int nroles, int nparams) {
    int cnt = 0;
    for (int i = 0; i < nroles; ++i) {
        if (roles[i] == ROLE_NONE) continue;
        ++cnt;
        for (int j = 0; j < i; ++j) {
            if (roles[j] == roles[i]) return false;
        }
    }
    return cnt == nparams;
}

}  // namespace

// -------- graph construction (public) --------

void graph_init(SfGraphT &g) {
    g.n = 0;
    g.cap = 64;
    g.kind.assign(g.cap + 1, 0);
    g.sub.assign(g.cap + 1, 0);
    g.a.assign(g.cap + 1, 0);
    g.b.assign(g.cap + 1, 0);
    g.c.assign(g.cap + 1, 0);
    g.konst.assign(g.cap + 1, 0.0);
}

int graph_add(SfGraphT &g, int kind, int sub, int a, int b, int c, double val) {
    double v = val;
    if (kind == OP_CONST && v == 0.0) v = 0.0;
    for (int i = 1; i <= g.n; ++i) {
        if (g.kind[i] != kind) continue;
        if (kind == OP_CONST) {
            if (const_eq(g.konst[i], v)) return i - 1;
        } else if (g.sub[i] == sub && g.a[i] == a && g.b[i] == b && g.c[i] == c) {
            return i - 1;
        }
    }
    if (g.n >= g.cap) graph_grow(g);
    ++g.n;
    int id = g.n - 1;
    g.kind[g.n] = kind;
    g.sub[g.n] = sub;
    g.a[g.n] = a;
    g.b[g.n] = b;
    g.c[g.n] = c;
    g.konst[g.n] = v;
    return id;
}

int graph_const(SfGraphT &g, double v) {
    double vv = v;
    if (vv == 0.0) vv = 0.0;
    return graph_add(g, OP_CONST, 0, 0, 0, 0, vv);
}

double graph_konst(const SfGraphT &g, int id) {
    if (id >= 0 && id < g.n && g.kind[id + 1] == OP_CONST) return g.konst[id + 1];
    return 0.0;
}

bool graph_is_konst(const SfGraphT &g, int id) {
    return id >= 0 && id < g.n && g.kind[id + 1] == OP_CONST;
}

int graph_un(SfGraphT &g, int op, int a) {
    if (graph_is_konst(g, a)) {
        double ka = graph_konst(g, a);
        return graph_const(g, un_scalar(op, ka));
    }
    if (op == UN_NEG) {
        if (g.kind[a + 1] == OP_UN && g.sub[a + 1] == UN_NEG) return g.a[a + 1];
    }
    return graph_add(g, OP_UN, op, a, 0, 0, 0.0);
}

int graph_neg(SfGraphT &g, int a) { return graph_un(g, UN_NEG, a); }

int graph_select(SfGraphT &g, int c, int a, int b) {
    if (graph_is_konst(g, c)) {
        double kc = graph_konst(g, c);
        if (kc == 0.0) return b;
        if (!(kc == kc)) return c;
        return a;
    }
    if (g.kind[c + 1] == OP_BIN && (g.sub[c + 1] == BIN_LT || g.sub[c + 1] == BIN_LE)) {
        if (graph_is_konst(g, a) && graph_konst(g, a) == 1.0 && graph_is_konst(g, b) &&
            graph_konst(g, b) == 0.0) {
            return c;
        }
    }
    return graph_add(g, OP_SELECT, 0, c, a, b, 0.0);
}

int graph_powi(SfGraphT &g, int a, int n) {
    if (n == 0) return graph_const(g, 1.0);
    if (n == 1) return a;
    if (graph_is_konst(g, a)) return graph_const(g, powi_scalar(graph_konst(g, a), n));
    return graph_add(g, OP_POWI, n, a, 0, 0, 0.0);
}

int graph_bin(SfGraphT &g, int op, int a, int b) {
    bool ha = graph_is_konst(g, a);
    bool hb = graph_is_konst(g, b);
    double ka = 0.0, kb = 0.0;
    if (ha) ka = graph_konst(g, a);
    if (hb) kb = graph_konst(g, b);
    if (ha && hb) return graph_const(g, bin_scalar(op, ka, kb));
    if (op == BIN_ADD && ha && ka == 0.0) return b;
    if ((op == BIN_ADD || op == BIN_SUB) && hb && kb == 0.0) return a;
    if (op == BIN_SUB && ha && ka == 0.0) return graph_neg(g, b);
    if (op == BIN_SUB && a == b) return graph_const(g, 0.0);
    if ((op == BIN_MUL || op == BIN_MULZ) &&
        ((ha && ka == 0.0) || (hb && kb == 0.0))) {
        return graph_const(g, 0.0);
    }
    if (op == BIN_MUL && ha && ka == 1.0) return b;
    if (op == BIN_MUL && hb && kb == 1.0) return a;
    if (op == BIN_MUL && ha && ka == -1.0) return graph_neg(g, b);
    if (op == BIN_MUL && hb && kb == -1.0) return graph_neg(g, a);
    if (op == BIN_DIV && ha && ka == 0.0) return graph_const(g, 0.0);
    if (op == BIN_DIV && hb && kb == 1.0) return a;
    if (op == BIN_DIV && hb && kb == -1.0) return graph_neg(g, a);
    if (op == BIN_POW) {
        if (hb) {
            if (kb == std::floor(kb) && std::fabs(kb) <= POWI_MAX_CONST) {
                return graph_powi(g, a, (int)kb);
            }
            if (kb == 0.5) return graph_un(g, UN_SQRT, a);
        }
    }
    int aa = a, bb = b;
    if ((op == BIN_ADD || op == BIN_MUL || op == BIN_MAX || op == BIN_MIN) && bb < aa) {
        int t = aa;
        aa = bb;
        bb = t;
    }
    return graph_add(g, OP_BIN, op, aa, bb, 0, 0.0);
}

int graph_diff(SfGraphT &g, int id0, int j, std::vector<int> &mkeys,
               std::vector<int> &mvals, int &nmemo) {
    int hit;
    if (memo_get(mkeys, mvals, nmemo, id0, hit)) return hit;
    int d;
    switch (g.kind[id0 + 1]) {
        case OP_CONST:
        case OP_VAR: d = graph_const(g, 0.0); break;
        case OP_PARAM:
            if (g.sub[id0 + 1] == j) {
                d = graph_const(g, 1.0);
            } else {
                d = graph_const(g, 0.0);
            }
            break;
        case OP_POWI: {
            int a = g.a[id0 + 1];
            int nn = g.sub[id0 + 1];
            int da = graph_diff(g, a, j, mkeys, mvals, nmemo);
            int kp = graph_bin(g, BIN_MUL, graph_const(g, (double)nn),
                               graph_powi(g, a, nn - 1));
            d = graph_bin(g, BIN_MUL, kp, da);
            break;
        }
        case OP_UN: {
            int a = g.a[id0 + 1];
            int da = graph_diff(g, a, j, mkeys, mvals, nmemo);
            if (graph_is_konst(g, da) && graph_konst(g, da) == 0.0) {
                d = da;
            } else {
                d = graph_bin(g, BIN_MUL, graph_un_deriv(g, g.sub[id0 + 1], a, id0), da);
            }
            break;
        }
        case OP_SELECT: {
            int da = graph_diff(g, g.b[id0 + 1], j, mkeys, mvals, nmemo);
            int db = graph_diff(g, g.c[id0 + 1], j, mkeys, mvals, nmemo);
            if (da == db) {
                d = da;
            } else {
                d = graph_select(g, g.a[id0 + 1], da, db);
            }
            break;
        }
        case OP_BIN: {
            int a = g.a[id0 + 1];
            int b = g.b[id0 + 1];
            int da = graph_diff(g, a, j, mkeys, mvals, nmemo);
            int db = graph_diff(g, b, j, mkeys, mvals, nmemo);
            d = graph_bin_deriv(g, g.sub[id0 + 1], a, b, da, db, id0);
            break;
        }
        default: d = graph_const(g, 0.0); break;
    }
    memo_put(mkeys, mvals, nmemo, id0, d);
    return d;
}

int graph_zeroed(SfGraphT &g, int id0, const std::vector<bool> &zero,
                 std::vector<int> &mkeys, std::vector<int> &mvals, int &nmemo) {
    int hit;
    if (memo_get(mkeys, mvals, nmemo, id0, hit)) return hit;
    int r;
    switch (g.kind[id0 + 1]) {
        case OP_SELECT:
            r = graph_select(g, g.a[id0 + 1],
                             graph_zeroed(g, g.b[id0 + 1], zero, mkeys, mvals, nmemo),
                             graph_zeroed(g, g.c[id0 + 1], zero, mkeys, mvals, nmemo));
            break;
        case OP_PARAM:
            if (zero[g.sub[id0 + 1] + 1]) {
                r = graph_const(g, 0.0);
            } else {
                r = id0;
            }
            break;
        case OP_CONST:
        case OP_VAR: r = id0; break;
        case OP_UN:
            r = graph_un(g, g.sub[id0 + 1],
                         graph_zeroed(g, g.a[id0 + 1], zero, mkeys, mvals, nmemo));
            break;
        case OP_BIN:
            r = graph_bin(g, g.sub[id0 + 1],
                          graph_zeroed(g, g.a[id0 + 1], zero, mkeys, mvals, nmemo),
                          graph_zeroed(g, g.b[id0 + 1], zero, mkeys, mvals, nmemo));
            break;
        case OP_POWI:
            r = graph_powi(g,
                           graph_zeroed(g, g.a[id0 + 1], zero, mkeys, mvals, nmemo),
                           g.sub[id0 + 1]);
            break;
        default: r = id0; break;
    }
    memo_put(mkeys, mvals, nmemo, id0, r);
    return r;
}

void graph_linear_params(const SfGraphT &g, int f, const std::vector<int> &grads, int n,
                         std::vector<int> &linear, int &nlin) {
    int nn = g.n;
    int ncols = std::max(1, n);
    std::vector<bool> deps((size_t)nn * ncols, false);  // deps(i,j) -> [(j-1)*nn + (i-1)]
    std::vector<bool> switches(n + 1, false);
    auto dep = [&](int i, int j) -> bool { return deps[(size_t)(j - 1) * nn + (i - 1)]; };
    auto set_dep = [&](int i, int j, bool v) { deps[(size_t)(j - 1) * nn + (i - 1)] = v; };
    for (int i = 1; i <= nn; ++i) {
        if (g.kind[i] == OP_PARAM) set_dep(i, g.sub[i] + 1, true);
        switch (g.kind[i]) {
            case OP_UN:
            case OP_POWI:
                for (int j = 1; j <= n; ++j)
                    set_dep(i, j, dep(i, j) || dep(g.a[i] + 1, j));
                break;
            case OP_BIN:
                for (int j = 1; j <= n; ++j)
                    set_dep(i, j,
                            dep(i, j) || dep(g.a[i] + 1, j) || dep(g.b[i] + 1, j));
                break;
            case OP_SELECT:
                for (int j = 1; j <= n; ++j)
                    set_dep(i, j, dep(i, j) || dep(g.a[i] + 1, j) ||
                                       dep(g.b[i] + 1, j) || dep(g.c[i] + 1, j));
                break;
            default: break;
        }
    }
    for (int i = 1; i <= f + 1; ++i) {
        if (g.kind[i] == OP_SELECT) {
            for (int j = 1; j <= n; ++j)
                switches[j] = switches[j] || dep(g.a[i] + 1, j);
        } else if (g.kind[i] == OP_BIN && (g.sub[i] == BIN_LT || g.sub[i] == BIN_LE)) {
            for (int j = 1; j <= n; ++j) switches[j] = switches[j] || dep(i, j);
        }
    }
    linear.assign(n, 0);
    nlin = 0;
    for (int j = 0; j < n; ++j) {  // outer: do j = 0, n-1
        if (switches[j + 1]) continue;
        if (dep(grads[j] + 1, j + 1)) continue;
        bool skip = false;
        for (int k = 0; k < nlin; ++k) {
            if (dep(grads[j] + 1, linear[k] + 1)) {
                skip = true;
                break;
            }
        }
        if (skip) continue;
        linear[nlin] = j;
        ++nlin;
    }
}

void build_program(const SfGraphT &g, const std::vector<int> &outs, int nout,
                   SfProgram &prog) {
    std::vector<bool> needed(g.n + 1, false);
    std::vector<int> reg(g.n + 1, 0);
    std::vector<int> stack(4 * g.n + 16);
    int sp = 0;
    for (int i = 1; i <= nout; ++i) {
        stack[sp] = outs[i - 1];
        ++sp;
    }
    while (sp > 0) {
        int cur = stack[sp - 1];
        --sp;
        if (needed[cur + 1]) continue;
        needed[cur + 1] = true;
        switch (g.kind[cur + 1]) {
            case OP_UN:
            case OP_POWI:
                stack[sp] = g.a[cur + 1];
                ++sp;
                break;
            case OP_BIN:
                stack[sp] = g.a[cur + 1];
                ++sp;
                stack[sp] = g.b[cur + 1];
                ++sp;
                break;
            case OP_SELECT:
                stack[sp] = g.a[cur + 1];
                ++sp;
                stack[sp] = g.b[cur + 1];
                ++sp;
                stack[sp] = g.c[cur + 1];
                ++sp;
                break;
            default: break;
        }
    }
    int nops = 0;
    for (int i = 1; i <= g.n; ++i)
        if (needed[i]) ++nops;
    prog.nops = nops;
    prog.nout = nout;
    prog.kind.assign(nops + 1, 0);
    prog.sub.assign(nops + 1, 0);
    prog.a.assign(nops + 1, 0);
    prog.b.assign(nops + 1, 0);
    prog.c.assign(nops + 1, 0);
    prog.konst.assign(nops + 1, 0.0);
    prog.gid.assign(nops + 1, 0);
    prog.out_reg.assign(nout + 1, 0);
    prog.is_scal.assign(nops + 1, false);
    int nsp = 0;
    for (int i = 1; i <= g.n; ++i) {
        if (!needed[i]) continue;
        ++nsp;
        reg[i] = nsp;
        prog.kind[nsp] = g.kind[i];
        prog.sub[nsp] = g.sub[i];
        prog.konst[nsp] = g.konst[i];
        prog.gid[nsp] = i;
        prog.a[nsp] = 0;
        prog.b[nsp] = 0;
        prog.c[nsp] = 0;
        switch (g.kind[i]) {
            case OP_UN:
            case OP_POWI: prog.a[nsp] = reg[g.a[i] + 1]; break;
            case OP_BIN:
                prog.a[nsp] = reg[g.a[i] + 1];
                prog.b[nsp] = reg[g.b[i] + 1];
                break;
            case OP_SELECT:
                prog.a[nsp] = reg[g.a[i] + 1];
                prog.b[nsp] = reg[g.b[i] + 1];
                prog.c[nsp] = reg[g.c[i] + 1];
                break;
            default: break;
        }
    }
    for (int i = 1; i <= nout; ++i) prog.out_reg[i] = reg[outs[i - 1] + 1];
    // scalar-register propagation, once at compile
    for (int i = 1; i <= nops; ++i) {
        switch (prog.kind[i]) {
            case OP_CONST:
            case OP_PARAM: prog.is_scal[i] = true; break;
            case OP_UN:
            case OP_POWI: prog.is_scal[i] = prog.is_scal[prog.a[i]]; break;
            case OP_BIN:
                prog.is_scal[i] = prog.is_scal[prog.a[i]] && prog.is_scal[prog.b[i]];
                break;
            case OP_SELECT:
                prog.is_scal[i] = prog.is_scal[prog.a[i]] && prog.is_scal[prog.b[i]] &&
                                  prog.is_scal[prog.c[i]];
                break;
            default: break;
        }
    }
}

// -------- parser entry points --------

void parser_fail(SfParser &p, const std::string &msg) {
    if (!p.failed) {
        p.failed = true;
        p.err = msg.substr(0, 512);  // p%err is character(len=512)
    }
}

void lex_expr(const std::string &s, int slen, SfParser &p, bool &ok) {
    ok = true;
    p.ntok = 0;
    int i = 1;
    while (i <= slen) {
        if (p.ntok >= (int)p.tkind.size()) break;
        char ch = s[i - 1];
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
            ++i;
            continue;
        }
        if ((ch >= '0' && ch <= '9') ||
            (ch == '.' && i < slen && s[i] >= '0' && s[i] <= '9')) {
            int start = i;
            while (i <= slen && ((s[i - 1] >= '0' && s[i - 1] <= '9') || s[i - 1] == '.')) ++i;
            if (i <= slen && (s[i - 1] == 'e' || s[i - 1] == 'E')) {
                int k = i + 1;
                if (k <= slen && (s[k - 1] == '+' || s[k - 1] == '-')) ++k;
                if (k <= slen && s[k - 1] >= '0' && s[k - 1] <= '9') {
                    i = k;
                    while (i <= slen && s[i - 1] >= '0' && s[i - 1] <= '9') ++i;
                }
            }
            std::string tok = s.substr(start - 1, i - start);
            char *end = nullptr;
            double val = std::strtod(tok.c_str(), &end);
            if (end == tok.c_str() || *end != '\0') {
                parser_fail(p, "bad number '" + sf_trim(tok) + "'");
                ok = false;
                return;
            }
            p.tkind[p.ntok] = TOK_NUM;
            p.tval[p.ntok] = val;
            ++p.ntok;
            continue;
        }
        if (is_alpha_ch(ch)) {
            int start = i;
            while (i <= slen && is_alnum_ch(s[i - 1])) ++i;
            int k = std::min(128, i - start);
            p.tkind[p.ntok] = TOK_NAME;
            p.tname[p.ntok] = s.substr(start - 1, k);
            ++p.ntok;
            continue;
        }
        if (ch == '*' && i < slen && s[i] == '*') {
            p.tkind[p.ntok] = TOK_OP;
            p.tch[p.ntok] = '^';
            ++p.ntok;
            i += 2;
            continue;
        }
        if (ch == '<' || ch == '>') {
            p.tkind[p.ntok] = TOK_CMP;
            p.tch[p.ntok] = ch;
            p.tinc[p.ntok] = false;
            if (i < slen && s[i] == '=') {
                p.tinc[p.ntok] = true;
                ++i;
            }
            ++p.ntok;
            ++i;
            continue;
        }
        if (std::string("+-*/^(),").find(ch) != std::string::npos) {
            p.tkind[p.ntok] = TOK_OP;
            p.tch[p.ntok] = ch;
            ++p.ntok;
            ++i;
            continue;
        }
        parser_fail(p, "unexpected character '" + std::string(1, ch) + "'");
        ok = false;
        return;
    }
}

void parser_init(SfParser &p, SfGraphT &g, int ntok_cap,
                 const std::vector<std::string> &vars, int nvars,
                 const std::vector<std::string> &params, int nparams, bool fixed) {
    p.g = &g;
    p.tkind.assign(ntok_cap, 0);
    p.tval.assign(ntok_cap, 0.0);
    p.tname.assign(ntok_cap, std::string());
    p.tch.assign(ntok_cap, 0);
    p.tinc.assign(ntok_cap, false);
    p.ntok = 0;
    p.pos = 0;
    p.failed = false;
    p.err.clear();
    p.nvars = nvars;
    p.pcap = std::max(16, 2 * (nparams + 64));
    p.vars.assign(std::max(1, nvars) + 1, std::string());
    p.params.assign(p.pcap + 1, std::string());
    for (int i = 1; i <= nvars; ++i) p.vars[i] = vars[i - 1];
    for (int i = 1; i <= nparams; ++i) p.params[i] = params[i - 1];
    p.nparams = nparams;
    p.fixed = fixed;
}

void parser_free(SfParser &p) {
    p.tkind.clear();
    p.tval.clear();
    p.tname.clear();
    p.tch.clear();
    p.tinc.clear();
    p.vars.clear();
    p.params.clear();
}

int parser_expression(SfParser &p) {
    int a = parser_arith(p, 0);
    if (p.failed) return a;
    if (p.pos >= p.ntok || p.tkind[p.pos] != TOK_CMP) return a;
    char ch = p.tch[p.pos];
    bool inc = p.tinc[p.pos];
    ++p.pos;
    int b = parser_arith(p, 0);
    if (p.failed) return a;
    if (p.pos < p.ntok && p.tkind[p.pos] == TOK_CMP) {
        parser_fail(p, "chained comparisons are not supported");
        return a;
    }
    int x, y;
    if (ch == '<') {
        x = a;
        y = b;
    } else {
        x = b;
        y = a;
    }
    if (inc) return graph_bin(*p.g, BIN_LE, x, y);
    return graph_bin(*p.g, BIN_LT, x, y);
}

// -------- structure detection (public) --------

void detect_spectral_prog(const SfProgram &prog, int nparams, SfDetected &det) {
    det.has = false;
    if (prog.nout != 1 || prog.out_reg[1] < 1) return;
    std::vector<int> leaves(512);
    int nleaf = 0;
    int budget = 4096;
    bool ok = true;
    spec_collect(prog, prog.out_reg[1], leaves, nleaf, budget, ok);
    if (!ok) return;
    std::vector<bool> seen(nparams + 1, false);
    std::vector<int> slots(nleaf);
    int nslots = 0;
    det.offset = false;
    bool have_kind = false;
    int kvar = -1;
    for (int i = 0; i < nleaf; ++i) {
        int kind, lparam, lamp, lslot, lvar;
        bool lsin;
        if (!spec_parse_leaf(prog, leaves[i], kind, lparam, lamp, lslot, lvar, lsin)) {
            ok = false;
            break;
        }
        if (kind == 1) {
            if (lparam < 0 || lparam >= nparams || seen[lparam + 1]) {
                ok = false;
                break;
            }
            seen[lparam + 1] = true;
            det.offset = true;
        } else {
            // NB: .NEQV. binds looser than .AND. in Fortran:
            // (have_kind .AND. det%is_sin) .NEQV. lsin would reject the first leaf.
            if (have_kind && (det.is_sin != lsin)) {
                ok = false;
                break;
            }
            if (kvar >= 0 && kvar != lvar) {
                ok = false;
                break;
            }
            have_kind = true;
            det.is_sin = lsin;
            kvar = lvar;
            if (lamp >= 0) {
                if (lamp >= nparams || seen[lamp + 1]) {
                    ok = false;
                    break;
                }
                seen[lamp + 1] = true;
            }
            if (lslot < 0 || lslot >= nparams || seen[lslot + 1]) {
                ok = false;
                break;
            }
            seen[lslot + 1] = true;
            slots[nslots] = lslot;
            ++nslots;
        }
    }
    bool all_seen = true;
    for (int i = 1; i <= nparams; ++i)
        if (!seen[i]) all_seen = false;
    if (!ok || nslots < 2 || !all_seen || !have_kind) return;
    det.slots.assign(nslots, 0);
    for (int i = 0; i < nslots; ++i) det.slots[i] = slots[i];
    det.has = true;
}

void detect_shape_prog(const SfProgram &prog, int nvars, int nparams, SfShape &shape) {
    shape.has = false;
    if (nvars != 1 || prog.nout < 1) return;
    int root = prog.out_reg[1];
    if (root < 1 || root > prog.nops) return;
    std::vector<int> terms(1024);
    int nterms;
    if (prog.kind[root] == OP_BIN && prog.sub[root] == BIN_ADD) {
        nterms = 0;
        prog_flatten(prog, root, BIN_ADD, terms, nterms);
        int base = -1;
        bool hg = false, hl = false;
        int ga = -1, la = -1;
        int gc = -1, gw = -1, lc = -1, lw = -1;
        double galpha = 0.0, lalpha = 0.0;
        for (int i = 0; i < nterms; ++i) {
            if (base < 0) base = prog_param(prog, terms[i]);
            if (!hg) {
                int amp;
                if (prog_gauss(prog, terms[i], amp, gc, gw, galpha)) {
                    hg = true;
                    ga = amp;
                }
            }
            if (!hl) {
                int amp;
                if (prog_lorentz(prog, terms[i], amp, lc, lw, lalpha)) {
                    hl = true;
                    la = amp;
                }
            }
        }
        int want = (base >= 0 ? 1 : 0) + (hg ? 1 : 0) + (hl ? 1 : 0);
        if (nterms == want) {
            if (hg && hl) {
                if (gc == lc && gw == lw && base >= 0) {
                    shape.roles = {gc, gw, base, ga, la};
                    shape.alpha = {galpha, lalpha};
                    if (roles_distinct(shape.roles, 5, nparams)) {
                        shape.kind = SHAPE_PEAK;
                        shape.has = true;
                    }
                }
            } else if (hg && base >= 0) {
                shape.roles = {gc, gw, base, ga, ROLE_NONE};
                shape.alpha = {galpha, 0.0};
                if (roles_distinct(shape.roles, 5, nparams)) {
                    shape.kind = SHAPE_PEAK;
                    shape.has = true;
                }
            } else if (hl && base >= 0) {
                shape.roles = {lc, lw, base, ROLE_NONE, la};
                shape.alpha = {0.0, lalpha};
                if (roles_distinct(shape.roles, 5, nparams)) {
                    shape.kind = SHAPE_PEAK;
                    shape.has = true;
                }
            }
        }
        return;
    }
    if (prog.kind[root] != OP_BIN || prog.sub[root] != BIN_MUL) return;
    // chirp first
    nterms = 0;
    prog_flatten(prog, root, BIN_MUL, terms, nterms);
    if (nterms == 2) {
        int amp = -1, argsreg = -1;
        for (int i = 0; i < nterms; ++i) {
            if (amp < 0) amp = prog_param(prog, terms[i]);
            if (argsreg < 0) argsreg = prog_sin_arg(prog, terms[i]);
        }
        if (amp >= 0 && argsreg > 0) {
            std::vector<int> tt(64);
            int nt = 0;
            prog_flatten(prog, argsreg, BIN_ADD, tt, nt);
            if (nt == 3) {
                int lin = -1, quadp = -1, phase = -1;
                for (int j = 0; j < nt; ++j) {
                    if (lin < 0) lin = prog_lin_param(prog, tt[j]);
                    if (quadp < 0) quadp = prog_quad_param(prog, tt[j]);
                    if (phase < 0) phase = prog_param(prog, tt[j]);
                }
                if (lin >= 0 && quadp >= 0 && phase >= 0) {
                    shape.roles = {amp, lin, quadp, phase, ROLE_NONE};
                    if (roles_distinct(shape.roles, 5, nparams)) {
                        shape.kind = SHAPE_CHIRP;
                        shape.has = true;
                    }
                }
            }
        }
    }
    if (shape.has) return;
    // AM
    if (nterms != 3) return;
    int amp = -1, carrier = -1, env = -1;
    for (int i = 0; i < nterms; ++i) {
        if (amp < 0) amp = prog_param(prog, terms[i]);
        int argsreg = prog_sin_arg(prog, terms[i]);
        if (argsreg > 0 && carrier < 0) carrier = prog_lin_param(prog, argsreg);
        if (prog_param(prog, terms[i]) < 0 && prog_sin_arg(prog, terms[i]) < 0 && env < 0)
            env = terms[i];
    }
    if (amp < 0 || carrier < 0 || env < 0) return;
    std::vector<int> tt(64);
    int nt = 0;
    prog_flatten(prog, env, BIN_ADD, tt, nt);
    int ones = 0;
    int depth = -1, modu = -1;
    for (int j = 0; j < nt; ++j) {
        if (prog_konst_is(prog, tt[j], 1.0)) ++ones;
        if (depth < 0) {
            int amp2;
            if (prog_cos_term(prog, tt[j], amp2, modu)) depth = amp2;
        }
    }
    if (nt == 2 && ones == 1 && depth >= 0) {
        shape.roles = {amp, depth, modu, carrier, ROLE_NONE};
        shape.alpha = {0.0, 0.0};
        if (roles_distinct(shape.roles, 5, nparams)) {
            shape.kind = SHAPE_AM;
            shape.has = true;
        }
    }
}
