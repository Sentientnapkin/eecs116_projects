"""mkdbg.py : r5.c -> dbg/r5dbg.c with cache hit/miss counters on stderr (diagnostic only, not part of the candidate)."""
s = open('r5.c').read()
a = "    if (put) kc_key(put, prev, x0, y0);\n#endif\n"
b = ("    if (put) kc_key(put, prev, x0, y0);\n"
     "    if (kc_use) { if (hit) r5_hit++; else { r5_miss++; if (r5_dbgn < 40 && kc_use->gen) { r5_dbgn++;"
     " fprintf(stderr, \"MISS f%d img %d/%d gen %u/%u x %.17g/%.17g y %.17g/%.17g\\n\", frame_no, kc_use->img, prev,"
     " kc_use->gen, kc_gen[prev], kc_use->x0, x0, kc_use->y0, y0); } } }\n"
     "    if (put) r5_put++;\n#endif\n")
assert s.count(a) == 1; s = s.replace(a, b)
a = "static KCache kc[MAX_TRACKS]; static KCache *kc_use, *kc_put;"
assert s.count(a) == 1; s = s.replace(a, a + " static int r5_hit, r5_miss, r5_put, r5_dbgn;")
a = "#if R5_PRE\n    { /* predict"
assert s.count(a) == 1
s = s.replace(a, "    if (frame_no % 50 == 0) fprintf(stderr, \"R5 f%d hit %d miss %d put %d\\n\", frame_no, r5_hit, r5_miss, r5_put);\n" + a)
open('dbg/r5dbg.c', 'w', newline='\n').write(s)
