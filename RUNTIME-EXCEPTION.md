# JNX Runtime Exception

JNX is licensed under the MIT License or the Apache License, Version 2.0, at your option (see [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE)).

As an additional permission to both licenses:

- The JNX compiler outputs (generated C code and other generated code) and the programs produced by compiling them do not have to be licensed under the JNX licenses because of that generated code.
- Programs produced by the `jinx` compiler that contain or link JNX runtime code may be distributed, in source or binary form, under any terms, including proprietary terms, without including the JNX license text or any JNX copyright or license notice.
- This applies to the JNX runtime, including `src/runtime.c`, `runtime/` (including the GPU backends in `runtime/gpu/`), and the runtime code that the compiler generates or embeds into its output.

This exception covers only the runtime code contained in or linked with such programs. Redistributing the JNX compiler, or the JNX runtime as a standalone component, is still subject to the MIT License or the Apache License 2.0.

Copyright (c) 2026-2027 Fedor Breugem (War Ants)
