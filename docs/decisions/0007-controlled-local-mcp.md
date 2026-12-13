# 0007 Use explicit requests for a local MCP tool server

**Status** Accepted for M7 on 14 December 2026.

Use the official MCP Python SDK 2.3.0 over stdio with an operator-owned Python executable. A fresh subprocess handles each attempt. This adds startup cost and gives each attempt an independent lifecycle without an HTTP listener. The client negotiates the protocol and discovers the capability within the operation deadline. The graph enforces its own deadline and charges the attempt before starting the client, including cases where discovery or transport fails. The SDK may spend additional time cleaning up a cancelled subprocess. [SDK transport lifecycle](https://py.sdk.modelcontextprotocol.io/client/transports/).

Only the explicit calculator and SQLSTATE lookup grammars authorize a call. The caller cannot select an executable, request arbitrary files, or pass SQL. The lookup uses five official PostgreSQL 17 conditions in a private in-memory SQLite database, initialized before enabling `query_only`. The query selects one row by its primary key. An unknown code is returned as a typed miss. [PostgreSQL 17 SQLSTATE reference](https://www.postgresql.org/docs/17/errcodes-appendix.html).

The calculator accepts binary addition, subtraction, multiplication and division, unary signs and parentheses. AST length, nesting, literal size and intermediate magnitude are bounded. Python floating-point arithmetic means rounding follows binary64. The outer expression grammar and evaluator reject calls, assignments, exponentiation and unsupported operators.

Both endpoints enforce strict schemas. The client checks its own output type, response size and lookup key and renders from typed values. Unstructured text and remote metadata supply no instructions. Document citation verification stays on the document route. Future combined requests need evidence modelling and semantic verification. The output cap governs accepted decoded responses and assumes the bundled or otherwise operator-approved subprocess.
