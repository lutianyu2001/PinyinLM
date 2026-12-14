// usage: session USER_DIR SCHEMA   stdin: a script, one action a line; prints what a user sees after each
// A frontend's session, scripted, on the librime the driver in eval/ was built for. At the end the
// session is closed and the user data is synced at once, as a frontend does when it saves. Lines:
//   type KEYS   the composition cleared, then KEYS typed (librime's key sequence: {BackSpace} etc. allowed)
//   key NAME    one key by name (BackSpace, space, Escape, Return)
//   pick N      the candidate at index N (from 0) of the whole menu selected, as a click on it
//   pickt TEXT  the first candidate whose text is TEXT selected (fails when the menu has none)
//   menu [N]    prints "> PREEDIT" and the first N candidates (default 5), "  i TEXT" each
//   # ...       a comment, printed as it is
// After every action a commit is printed as "= TEXT". The engine's warnings and errors go to stderr.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rime_api.h"

static RimeApi *api;

static void commits(RimeSessionId s) {
  RIME_STRUCT(RimeCommit, c);
  if (api->get_commit(s, &c)) {
    printf("= %s\n", c.text ? c.text : "");
    api->free_commit(&c);
  }
}

static int pick_text(RimeSessionId s, const char *text) {
  RimeCandidateListIterator it = {0};
  if (!api->candidate_list_begin(s, &it)) return 0;
  int found = -1;
  while (found < 0 && api->candidate_list_next(&it))
    if (it.candidate.text && !strcmp(it.candidate.text, text)) found = it.index;
  api->candidate_list_end(&it);
  return found >= 0 && api->select_candidate(s, (size_t)found);
}

static void menu(RimeSessionId s, int n) {
  RIME_STRUCT(RimeContext, ctx);
  if (!api->get_context(s, &ctx)) return;
  printf("> %s\n", ctx.composition.preedit ? ctx.composition.preedit : "");
  api->free_context(&ctx);
  RimeCandidateListIterator it = {0};
  if (!api->candidate_list_begin(s, &it)) return;
  for (int i = 0; i < n && api->candidate_list_next(&it); i++) printf("  %d %s\n", i, it.candidate.text);
  api->candidate_list_end(&it);
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: session USER_DIR SCHEMA < script\n");
    return 2;
  }
  api = rime_get_api();
  RIME_STRUCT(RimeTraits, traits);
  traits.shared_data_dir = "/usr/share/rime-data";
  traits.user_data_dir = argv[1];
  traits.app_name = "rime.sentence_maker.session";
  traits.min_log_level = 1;
  traits.log_dir = "";
  api->setup(&traits);
  api->initialize(&traits);
  if (api->start_maintenance(True)) api->join_maintenance_thread();
  RimeSessionId s = api->create_session();
  if (!api->select_schema(s, argv[2])) {
    fprintf(stderr, "no schema %s\n", argv[2]);
    return 1;
  }
  char line[4096];
  while (fgets(line, sizeof line, stdin)) {
    line[strcspn(line, "\n")] = 0;
    if (!*line) continue;
    if (line[0] == '#') {
      printf("%s\n", line);
      continue;
    }
    char *arg = strchr(line, ' ');
    if (arg) *arg++ = 0;
    if (!strcmp(line, "type") && arg) {
      api->clear_composition(s);
      api->simulate_key_sequence(s, arg);
    } else if (!strcmp(line, "key") && arg) {
      char k[256];
      snprintf(k, sizeof k, "{%s}", arg);
      api->simulate_key_sequence(s, k);
    } else if (!strcmp(line, "pick") && arg) {
      api->select_candidate(s, (size_t)atoi(arg));
    } else if (!strcmp(line, "pickt") && arg) {
      if (!pick_text(s, arg)) {
        fprintf(stderr, "session: no candidate %s\n", arg);
        return 3;
      }
    } else if (!strcmp(line, "menu")) {
      menu(s, arg ? atoi(arg) : 5);
    } else {
      fprintf(stderr, "session: no such action: %s\n", line);
      return 2;
    }
    commits(s);
  }
  api->destroy_session(s);
  if (!api->sync_user_data()) {
    fprintf(stderr, "sync_user_data did not start\n");
    return 1;
  }
  api->join_maintenance_thread();
  api->finalize();
  return 0;
}
