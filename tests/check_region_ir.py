#!/usr/bin/env python3
"""Check JIR (stdin) for region cleanup.
A normal RegionExit is printed at the same indentation as its RegionEnter; an early exit emitted
before a `return` / `?` error-return is printed deeper (inside the branch). Checks:
  * every `return` while regions are open is immediately preceded by RegionExit for every open
    region, innermost first;
  * every region is exited exactly once on the normal path (matching indentation);
  * no region is left open at the end of a function.
Exit 1 on any violation."""
import sys, re
funcs, cur = {}, None
for line in sys.stdin.read().splitlines():
    if re.match(r'^(fn|@fused fn|kernel fn) ', line):
        cur = line; funcs[cur] = []
    elif cur is not None:
        funcs[cur].append(line)
problems, checked = [], 0
for fname, body in funcs.items():
    stack = []      # (name, indent)
    pending = []    # early exits seen, not yet consumed by a return
    for raw in body:
        if not raw.strip():
            continue
        ind = len(raw) - len(raw.lstrip())
        line = raw.strip()
        m = re.match(r'RegionEnter (\w+)\(', line)
        if m:
            if pending:
                problems.append(f"{fname}: early RegionExit {pending} not followed by return")
            pending = []
            stack.append((m.group(1), ind)); continue
        m = re.match(r'RegionExit (\w+)$', line)
        if m:
            name = m.group(1)
            if stack and stack[-1] == (name, ind):
                if pending:
                    problems.append(f"{fname}: early RegionExit {pending} not followed by return")
                pending = []
                stack.pop()
            else:
                pending.append(name)
            continue
        if line.startswith('return'):
            if stack:
                checked += 1
                want = [n for n, _ in reversed(stack)]
                if pending != want:
                    problems.append(f"{fname}: '{line}' inside regions {want[::-1]} is preceded by exits {pending}, expected {want}")
            elif pending:
                problems.append(f"{fname}: RegionExit {pending} outside any region")
            pending = []; continue
        if pending:
            problems.append(f"{fname}: early RegionExit {pending} not followed by return")
            pending = []
    if pending:
        problems.append(f"{fname}: dangling RegionExit {pending}")
    if stack:
        problems.append(f"{fname}: regions not exited on the normal path: {[n for n, _ in stack]}")
if checked == 0:
    problems.append("no return inside a region found; test is vacuous")
if problems:
    print("\n".join(problems)); sys.exit(1)
print(f"{checked} return(s) inside regions checked")
