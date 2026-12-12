// usage: driver USER_DIR SCHEMA [N]   stdin: one key sequence per line; prints preedit and top-N candidates
//        driver --version                prints the version of the librime it runs on and its plugins (lua, octagram)
// Build it with build_driver.sh, against a librime 1.18.0 or newer with librime-lua.
// A line "keys<TAB>context[<TAB>...]" also sets the session property sentence_maker_context to the context
// (read by sentence_maker.lua when SENTENCE_MAKER_CONTEXT_PROPERTY is set, in place of the commit history).
// With DRIVER_KEY_TIMES=FILE the keys are typed one at a time and FILE gets, per key,
// "keys so far<TAB>ms<TAB>ms of it in get_context": the time from the key to the first page of candidates
// being ready (process_key, then get_context, which makes the engine fill the page). The keys must then be
// plain characters, not {names}.
// With DRIVER_COMMIT set, each line ends by committing the composition (its first candidate, as the space key does)
// in place of clearing it, as a user typing one input after another does: the commit is what the engine's user
// dictionary learns from, and what the sentence maker's per-commit work runs on.
// With DRIVER_MEMORY=FILE (Linux), FILE gets the process's memory once the input is used up, "name<TAB>KiB" from
// /proc/self/status: VmHWM (the largest resident size it had), VmRSS, and VmRSS's parts RssAnon (its own
// memory: heaps, the Lua state), RssFile (pages of mapped files: dictionaries, grammar models, libraries) and
// RssShmem; VmSwap, the part of its own memory the system has swapped out (not in VmRSS; when it is not 0, or
// VmRSS is well below VmHWM, the machine was short of memory and RssFile is too low); then AnonPeak, the largest
// RssAnon + VmSwap seen after any input line; FILE.lines gets that sum after every input line, one per line.
// With DRIVER_SMAPS=FILE (Linux), FILE gets a copy of /proc/self/smaps at that same moment: the resident size of
// every mapping. An input line "#clear_refs" clears the referenced marks
// of the process's pages, so that the Referenced values in that copy count only the pages used after the line:
// the kernel maps the cached pages around each page a mapped file is first read at, so Rss alone overstates what
// the lookups read. (The marks are set again by the processor only for pages whose address translation it has to
// look up anew, so the line also unmaps a scratch mebibyte, which makes the kernel drop the cached translations.)
// The engine is started with a full check of the deployment (start_maintenance(True)), so that a changed user
// directory is rebuilt. For that check librime reads each dictionary source file into memory to compare checksums
// (rime-ice: a peak of 50 MiB), and the C library keeps the freed memory, so the process's own memory reads higher
// for the rest of the run (rime-ice: 57 MiB where it is 21 MiB). With DRIVER_NO_FULL_CHECK set the engine starts
// with start_maintenance(False), as input method frontends do at their start, which only compares modification
// times: use it, on a user directory already deployed, when measuring memory. The engine then still runs the full
// check when it finds the user directory changed since the last one, which the start after the first deployment
// can (that start creates the user dictionaries' directories); the driver says so on stderr ("maintenance ran"),
// and the measurement is to be repeated.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include "rime_api.h"
// a field of /proc/self/status, in KiB (which the file itself labels kB)
static long status_kib(const char* name) {
  FILE* f = fopen("/proc/self/status", "r");
  if (!f) return -1;
  char line[256];
  long kib = -1;
  size_t n = strlen(name);
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, name, n) && line[n] == ':') { kib = atol(line + n + 1); break; }
  fclose(f);
  return kib;
}
int main(int argc, char** argv) {
  RimeApi* api = rime_get_api();
  if (argc > 1 && !strcmp(argv[1], "--version")) { // the version, then the plugins it has, tab-separated
    printf("%s", api->get_version ? api->get_version() : "unknown");
    const char* plugins[] = {"lua", "octagram"};
    for (int i = 0; i < 2; i++)
      if (api->find_module && api->find_module(plugins[i])) printf("\t%s", plugins[i]);
    printf("\n");
    return 0;
  }
  RIME_STRUCT(RimeTraits, traits);
  traits.shared_data_dir = "/usr/share/rime-data";
  traits.user_data_dir = argv[1];
  traits.app_name = "rime.lmtest";
  traits.min_log_level = 2;
  api->setup(&traits);
  api->initialize(&traits);
  int quick = getenv("DRIVER_NO_FULL_CHECK") != NULL;
  if (api->start_maintenance(quick ? False : True)) {
    if (quick) fprintf(stderr, "driver: maintenance ran\n");
    api->join_maintenance_thread();
  }
  RimeSessionId s = api->create_session();
  if (!api->select_schema(s, argv[2])) { fprintf(stderr, "no schema %s\n", argv[2]); return 1; }
  int n = argc > 3 ? atoi(argv[3]) : 10;
  char line[4096];
  const char* times_path = getenv("DRIVER_KEY_TIMES");
  FILE* times = times_path ? fopen(times_path, "w") : NULL;
  const char* memory_path = getenv("DRIVER_MEMORY");
  int commit = getenv("DRIVER_COMMIT") != NULL;
  long anon_peak = 0;
  FILE* memory_lines = NULL;
  if (memory_path) {
    char lines_path[4096];
    snprintf(lines_path, sizeof lines_path, "%s.lines", memory_path);
    memory_lines = fopen(lines_path, "w");
  }
  while (fgets(line, sizeof line, stdin)) {
    line[strcspn(line, "\n")] = 0;
    if (!*line) continue;
    if (!strcmp(line, "#clear_refs")) {
      FILE* c = fopen("/proc/self/clear_refs", "w");
      if (c) { fputs("1", c); fclose(c); }
      void* scratch = mmap(NULL, 1 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (scratch != MAP_FAILED) { memset(scratch, 1, 1 << 20); munmap(scratch, 1 << 20); }
      continue;
    }
    char* tab = strchr(line, '\t');
    if (tab) {
      *tab = 0;
      char* end = strchr(tab + 1, '\t');
      if (end) *end = 0;
      api->set_property(s, "sentence_maker_context", tab + 1);
    }
    api->clear_composition(s);
    if (times) {
      for (char* k = line; *k; k++) {
        struct timespec a, m, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        api->process_key(s, (unsigned char)*k, 0);
        clock_gettime(CLOCK_MONOTONIC, &m);
        RIME_STRUCT(RimeContext, c);
        api->get_context(s, &c);
        clock_gettime(CLOCK_MONOTONIC, &b);
        api->free_context(&c);
        fprintf(times, "%.*s\t%.3f\t%.3f\n", (int)(k - line + 1), line,
                (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6,
                (b.tv_sec - m.tv_sec) * 1e3 + (b.tv_nsec - m.tv_nsec) / 1e6);
      }
    } else {
      api->simulate_key_sequence(s, line);
    }
    RIME_STRUCT(RimeContext, ctx);
    api->get_context(s, &ctx);
    printf("> %s  [%s]\n", line, ctx.composition.preedit ? ctx.composition.preedit : "");
    api->free_context(&ctx);
    RimeCandidateListIterator it = {0};
    if (api->candidate_list_begin(s, &it)) {
      while (api->candidate_list_next(&it) && it.index < n)
        printf("  %d %s\t%s\n", it.index, it.candidate.text, it.candidate.comment ? it.candidate.comment : "");
      api->candidate_list_end(&it);
    }
    fflush(stdout);
    if (commit) {
      api->commit_composition(s);
      RIME_STRUCT(RimeCommit, c);
      if (api->get_commit(s, &c)) api->free_commit(&c);
    }
    if (memory_path) {
      long a = status_kib("RssAnon") + status_kib("VmSwap");
      if (a > anon_peak) anon_peak = a;
      if (memory_lines) fprintf(memory_lines, "%ld\n", a);
    }
  }
  if (times) fclose(times);
  if (memory_lines) fclose(memory_lines);
  if (memory_path) {
    FILE* m = fopen(memory_path, "w");
    const char* names[] = {"VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem", "VmSwap"};
    if (m) {
      for (int i = 0; i < 6; i++) fprintf(m, "%s\t%ld\n", names[i], status_kib(names[i]));
      fprintf(m, "AnonPeak\t%ld\n", anon_peak);
      fclose(m);
    }
  }
  const char* smaps_path = getenv("DRIVER_SMAPS");
  if (smaps_path) {
    FILE* in = fopen("/proc/self/smaps", "r");
    FILE* out = fopen(smaps_path, "w");
    if (in && out)
      while (fgets(line, sizeof line, in)) fputs(line, out);
    if (in) fclose(in);
    if (out) fclose(out);
  }
  api->destroy_session(s);
  api->finalize();
  return 0;
}
