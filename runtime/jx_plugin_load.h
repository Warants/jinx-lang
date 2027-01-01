/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Copyright (c) 2026-2027 Fedor Breugem (War Ants) */
/* JNX runtime exception: programs produced by the jinx compiler that contain or link */
/* this runtime code may be distributed under any terms without including the JNX */
/* license text or notice. See RUNTIME-EXCEPTION.md. */

/* jx_plugin_load.h — W1: veilig laden van plugins/gedeelde bibliotheken (C11, geen externe afhankelijkheden).
 *
 * Regels (identiek aan `jinx plugin-verify` in src/plugin.rs):
 *  - alleen een absoluut, gecanoniseerd pad (relatieve paden en kale namen worden geweigerd);
 *  - geen symlink als laatste paddeel en geen symlink in een paddeel (canoniek pad == opgegeven pad);
 *    op Windows worden reparse points geweigerd;
 *  - een verplichte SHA-256-pin (64 hextekens); de hash wordt berekend over het al geopende bestand;
 *  - pas daarna laden: op Linux via /proc/self/fd/<fd> van datzelfde geopende bestand (geen TOCTOU-wissel),
 *    elders via het gecontroleerde absolute pad; op Windows met
 *    LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32),
 *    zodat de huidige werkmap en PATH niet in de zoekvolgorde zitten.
 * Foutcodes: 0 = ok, 1 = relatief pad, 2 = symlink/reparse point of niet canoniek, 3 = geen gewoon bestand
 *            of niet te openen, 4 = ontbrekende/ongeldige pin, 5 = hash komt niet overeen, 6 = laden mislukt. */
#ifndef JX_PLUGIN_LOAD_H
#define JX_PLUGIN_LOAD_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
void *jx_plugin_load_verified(const char *path, const char *sha256_hex, int *err);
int jx_plugin_sha256_file(const char *path, char out_hex[65]);
const char *jx_plugin_strerror(int err);
void jx_plugin_close(void *handle);
#ifdef _WIN32
#define JX_LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR 0x00000100u
#define JX_LOAD_LIBRARY_SEARCH_SYSTEM32     0x00000800u
#endif
#ifdef __cplusplus
}
#endif
#endif
