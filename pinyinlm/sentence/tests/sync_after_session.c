// usage: sync_after_session USER_DIR SCHEMA   stdin: one key sequence per line, each committed
// Does what a frontend does when it saves: types in one session, ends the session, and at once asks the engine
// to sync the user data, waiting for that to finish. The engine's log goes to stderr. Built and run by
// sync_after_session.sh.
#include <stdio.h>
#include <string.h>
#include "rime_api.h"
int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: sync_after_session USER_DIR SCHEMA\n"); return 2; }
  RimeApi* api = rime_get_api();
  RIME_STRUCT(RimeTraits, traits);
  traits.shared_data_dir = "/usr/share/rime-data";
  traits.user_data_dir = argv[1];
  traits.app_name = "rime.lmtest";
  traits.min_log_level = 1;
  api->setup(&traits);
  api->initialize(&traits);
  if (api->start_maintenance(True)) api->join_maintenance_thread();
  RimeSessionId s = api->create_session();
  if (!api->select_schema(s, argv[2])) { fprintf(stderr, "no schema %s\n", argv[2]); return 1; }
  char line[4096];
  while (fgets(line, sizeof line, stdin)) {
    line[strcspn(line, "\n")] = 0;
    if (!*line) continue;
    api->clear_composition(s);
    api->simulate_key_sequence(s, line);
    RIME_STRUCT(RimeContext, ctx);
    api->get_context(s, &ctx); // makes the engine fill the first page of candidates
    api->free_context(&ctx);
    api->commit_composition(s);
    RIME_STRUCT(RimeCommit, c);
    if (api->get_commit(s, &c)) { printf("%s\n", c.text); api->free_commit(&c); }
  }
  api->destroy_session(s);
  if (!api->sync_user_data()) { fprintf(stderr, "sync_user_data did not start\n"); return 1; }
  api->join_maintenance_thread();
  api->finalize();
  return 0;
}
