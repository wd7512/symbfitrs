// Expression DAG (hash-consed), parser, symbolic differentiation, program
// building, and compile-time structure detection.
// Translated from the Fortran branch's `module sf_graph` (fortran/sf_graph.f90).
#pragma once

#include <string>
#include <vector>

#include "sf_types.hpp"

constexpr int TOK_NUM = 1;
constexpr int TOK_NAME = 2;
constexpr int TOK_CMP = 3;
constexpr int TOK_OP = 4;

// Hash-consed expression graph. Node storage is 1-based (index 0 unused);
// node ids handed out by graph_add are 0-based, exactly as in the Fortran.
struct SfGraphT {
    int n = 0;
    int cap = 0;
    std::vector<int> kind, sub, a, b, c;  // 1-based
    std::vector<double> konst;            // 1-based
};

struct SfParser {
    int ntok = 0;
    std::vector<int> tkind;  // token stream, 0-based
    std::vector<double> tval;
    std::vector<std::string> tname;
    std::vector<char> tch;
    std::vector<bool> tinc;
    int pos = 0;  // next token (0-based)
    SfGraphT *g = nullptr;
    std::vector<std::string> vars;  // 1-based
    int nvars = 0;
    std::vector<std::string> params;  // 1-based
    int nparams = 0;
    int pcap = 0;
    bool fixed = false;
    bool failed = false;
    std::string err;
};

void graph_init(SfGraphT &g);
int graph_add(SfGraphT &g, int kind, int sub, int a, int b, int c, double val);
int graph_const(SfGraphT &g, double v);
double graph_konst(const SfGraphT &g, int id);
bool graph_is_konst(const SfGraphT &g, int id);
int graph_un(SfGraphT &g, int op, int a);
int graph_neg(SfGraphT &g, int a);
int graph_select(SfGraphT &g, int c, int a, int b);
int graph_powi(SfGraphT &g, int a, int n);
int graph_bin(SfGraphT &g, int op, int a, int b);

int graph_diff(SfGraphT &g, int id0, int j, std::vector<int> &mkeys,
               std::vector<int> &mvals, int &nmemo);
int graph_zeroed(SfGraphT &g, int id0, const std::vector<bool> &zero,
                 std::vector<int> &mkeys, std::vector<int> &mvals, int &nmemo);
void graph_linear_params(const SfGraphT &g, int f, const std::vector<int> &grads, int n,
                         std::vector<int> &linear, int &nlin);
void build_program(const SfGraphT &g, const std::vector<int> &outs, int nout,
                   SfProgram &prog);

void parser_fail(SfParser &p, const std::string &msg);
void lex_expr(const std::string &s, int slen, SfParser &p, bool &ok);
void parser_init(SfParser &p, SfGraphT &g, int ntok_cap,
                 const std::vector<std::string> &vars, int nvars,
                 const std::vector<std::string> &params, int nparams, bool fixed);
void parser_free(SfParser &p);
int parser_expression(SfParser &p);

void detect_spectral_prog(const SfProgram &prog, int nparams, SfDetected &det);
void detect_shape_prog(const SfProgram &prog, int nvars, int nparams, SfShape &shape);
