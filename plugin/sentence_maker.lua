-- sentence_maker.lua — lua_translator that composes whole sentences with the character LM.
--
-- The schema's own translator supplies the words: queried at every reachable position of the input,
-- it gives each word starting there (its span and dictionary weight), which together form a word
-- lattice. A beam search over the lattice picks the sentence; a hypothesis scores
--     sum of the LM's per-character scores + lambda * sum of (dictionary weight - word_penalty).
-- The penalty per word is what librime's own sentence maker (Poet, no grammar) adds: log(1e-8) per
-- word; without it the search breaks the input into short words.
-- User words (from the user dictionary; see "User words" in M.init): such a word weighs at least the dictionary's
-- own entry of it, and one of two or more characters the dictionary lacks scores no character below
-- `user_lm_floor` in the LM. With `user_bonus`, one of two or more characters also counts as the most common word
-- over its keys plus that. With `user_table` (default) the positions are queried in a translator without the user
-- dictionary, and the user's words are read from the dictionary itself along the syllables the engine cut the
-- keys into (see "Reading the user dictionary" at user_entry).
-- Per end position only the `expand` best extensions by a cheap estimate (first character scored,
-- later characters of the word guessed) are scored in full, and each position keeps `beam` hypotheses.
-- The best sentence is yielded first.
--
-- Incremental across keystrokes: LM states (charmodel.lua; a state keeps the scores asked of it) are
-- memoized by the text they cover (after the context), so typing one more letter only runs the model on
-- what is new.
-- The memo is dropped when the context changes or grows past a size limit, and goes back to its root when the
-- composition is cleared without a commit (Esc; an evaluation driver between its inputs), where the context stays.
-- With `max_steps` (default 8), one keystroke's search runs at most that many model steps; characters it cannot
-- reach are scored as if right after the context, and the next keystrokes go on from the memo.
--
-- The context is a window on the recently committed text (commit history, then the candidates picked in
-- earlier segments of the input and not committed yet) that grows as text is committed; the committed
-- sentence's states are usually memoized already, so a commit costs no model steps. Once the window would
-- pass `context_max` characters it moves on to a window that starts `context_max - context_min` characters
-- later, whose states are computed in the background by cheap
-- keystrokes (each tops up to `background_steps` model steps).
--
-- The model was trained on windows of <|start|> and at most context - 1 more tokens, so no state it scores
-- from is deeper than that: where the context plus a hypothesis would be longer, the hypothesis' states
-- run in a later window with its own <|start|>, which leaves out the first window_start characters of the
-- context plus hypothesis (a multiple of `window_shift`, so that the states of a growing sentence share a
-- window and are memoized like the others).
--
-- The same module's filter (sentence_maker.rank, see "Word ranking" below) orders the first candidates of
-- the menu by the same score, so that a word picked from the input is the most fitting one too.
--
-- Schema patch:
--   engine/translators/@before 0: lua_translator@*sentence_maker
--   engine/filters: [..., uniquifier, lua_filter@*sentence_maker*rank]   (optional: the word ranking)
--   pin_cand_filter: []                               (rime_ice: pinned candidates would go before the sentence)
--   sentence_maker/model: pinyinlm.safetensors      (in the user directory, else the shared one; kernel cache:
--     <model>.cache, in the user directory for a model in the shared one)
--     (a name, or an absolute path: /..., on Windows also C:/... . When the file cannot be loaded, the only
--     candidate of every input is a message saying so, and with the ranking filter nothing else is offered:
--     the schema types nothing until the path is right)
--   sentence_maker/beam: 5, sentence_maker/expand: 10, sentence_maker/lambda: 0.4
--   sentence_maker/word_penalty: 10.0
--   sentence_maker/reading_share: 1.0                  (a single character of LESSER_READING typed with a reading
--                                                        the dictionary weighs below its commonest one is charged
--                                                        this times ln(commonest weight / weight); 0: off, see
--                                                        "Lesser readings")
--   sentence_maker/user_bonus: 3.0                     (a user-dictionary word of two or more characters over
--                                                        the most common one there; unset: off, see "User words")
--   sentence_maker/user_floor: true                    (a user-dictionary word weighs no less than the
--                                                        dictionary's own entry of it)
--   sentence_maker/user_lm_floor: -5.0                 (a user-dictionary word of two or more characters that the
--                                                        dictionary lacks: no character of it scores below this in
--                                                        the LM)
--   sentence_maker/user_table: true                    (user words read from the user dictionary along the
--                                                        engine's syllables; false: from the translator, which
--                                                        queries every position twice; needs user_floor)
--   sentence_maker/user_loose: 50                      (user words ending in abbreviated syllables a position takes,
--                                                        the heaviest)
--   sentence_maker/own_words: [cn_dicts/mydict.dict.yaml]   (the user's own dictionaries: their words of two or
--                                                        more characters count as user words; unset: none)
--   sentence_maker/learn_corrections: true             (words picked and then our sentence, committed, go into the
--                                                        user dictionary as one word; needs user_floor; see learn)
--   sentence_maker/english: table_translator@melt_eng  (an input that is one English word: the word first where
--                                                        the engine alone shows it first; see "English words")
--   sentence_maker/opencc: t2s.json                  (an OpenCC configuration that converts the engine's words before they
--                                                        are scored, for a schema whose dictionary is in traditional
--                                                        characters and that simplifies only at output, such as
--                                                        luna_pinyin_simp: the model reads simplified text; unset: none)
--   sentence_maker/banned: banned_phrase.txt           (phrases no sentence contains and the menu leaves out, a
--                                                        phrase a line; in the user directory)
--   sentence_maker/min_keys: 1                        (no sentence for shorter inputs; ranked all the same)
--   sentence_maker/max_words: 100                     (words taken from the engine per position)
--   sentence_maker/lattice_lookahead: 20              (keys a query sees, 0: the rest; not exact, see lattice)
--   sentence_maker/lattice_lookahead_trim: true       (a shortened query ends after its last vowel, n or g)
--   sentence_maker/context_min: 20, sentence_maker/context_max: 32
--   sentence_maker/background_steps: 4
--   sentence_maker/max_steps: 8                       (model steps per keystroke's search; 0: no limit)
--   sentence_maker/bare_steps: 4                      (model steps, background ones included, of a keystroke
--     whose input ends in a bare initial, "...yanj": default max_steps; see "Bare initials")
--   sentence_maker/long_keys: 64, sentence_maker/long_steps: 4   (an input of more than long_keys keys: at most
--     long_steps model steps a keystroke, and no word ranking; long_keys 0: no such limit; see "Long inputs")
--   sentence_maker/pair_cost: 1.3                     (steps a pair of states counts, see "Two states at once")
--   sentence_maker/rank_pool: 20, sentence_maker/rank_top: 5   (word ranking: candidates taken, placed)
--   sentence_maker/emoji_at: 5                        (menu position of an emoji among the ranked candidates;
--     two or more start one place higher; 0: emoji keep their places; see the word ranking)
--   sentence_maker/rank_steps: 0                      (spare model steps the ranking may take, of max_steps)
--   sentence_maker/score_steps: 4                     (model steps one call of M.score may take; see "Scoring
--     other text")
--   sentence_maker/window_shift: 32                   (characters a later window leaves out, in steps)
--   sentence_maker/carry_over: true                   (false: the memo is dropped at every keystroke)
--   sentence_maker/timing_log: FILE                   (measurement: a line per keystroke in FILE in the user
--     directory, "keys so far<TAB>ms<TAB>model states computed<TAB>ms of it building the lattice<TAB>background
--     steps", with the word ranking also "<TAB>ms of it ranking<TAB>ranking steps"; no text is written.
--     ms is the processor time of this module's translator and filter, without the engine's own work.)

-- The module's Lua files are looked up in the user directory, then in the shared one, where an installer may put
-- them for every user of the machine.
package.path = rime_api.get_user_data_dir() .. "/lua/?.lua;"
  .. rime_api.get_shared_data_dir() .. "/lua/?.lua;" .. package.path
-- Under LuaJIT (a librime-lua built against it) the model is charmodel_jit.lua: the same logits, kernels that
-- LuaJIT compiles, and the parts of the Lua 5.3+ library this module uses (utf8, table.unpack).
local charmodel = require(jit and "charmodel_jit" or "charmodel")
local utf8 = utf8 or charmodel.utf8
local unpack = table.unpack or unpack

local M = {}
M.banned = {} -- banned phrases (set in M.init), for the ranking filter
local INTERNAL = -1.0 -- guessed score of each later character of a word whose state is not computed
local MEMO_LIMIT = 4000
local WORD_MEMO = 1000 -- entries of plain_words' memos (preedits and texts) before they start again: 250-2000 timed
-- alike, 16000 slower than none (the collector's passes over them)

local shared = {} -- model path -> model, so several sessions share one copy

-- The words as the model reads them (sentence_maker/opencc). Luna Pinyin, Rime's default, keeps its dictionary in
-- traditional characters and its simplified schema converts only what it outputs, with OpenCC's t2s.json; the model
-- was trained on simplified text, so it scored traditional words as unknown ones and came out below Luna itself (24
-- of the first 100 web test cases against Luna's 50). The same conversion done on each word before it enters the
-- lattice gave 73. Remembered per text: the same words come back at every keystroke.
local occ, occ_memo = nil, {}
local function T(text)
  if not occ then return text end
  local t = occ_memo[text]
  if not t then t = occ:convert_text(text); occ_memo[text] = t end
  return t
end

-- A file named in the schema: as it is when the name is an absolute path (/..., or on Windows C:/..., C:\... and
-- \\server\...), otherwise inside the user directory, or inside the shared one when only that one has it. The
-- second result is true for a file found in the shared directory, which the user may not be able to write.
function M.resolve(file)
  if file:sub(1, 1) == "/" or file:find("^%a:[/\\]") or file:sub(1, 2) == "\\\\" then return file end
  local user = rime_api.get_user_data_dir() .. "/" .. file
  local fh = io.open(user, "rb")
  if fh then fh:close(); return user end
  local common = rime_api.get_shared_data_dir() .. "/" .. file
  fh = io.open(common, "rb")
  if fh then fh:close(); return common, true end
  return user
end

-- The recently committed text, at least 2 * context_max characters of it when there is that much.
-- A translator's candidates for a query. librime 1.17.0 gives nil when it has none (1.10 an empty translation), and
-- iterating nil failed there, so that keystroke got no sentence.
local function candidates(translator, q, sg)
  local translation = translator:query(q, sg)
  if translation then return translation:iter() end
  return function() return nil end
end

local function history(env)
  if env.context_property then return env.engine.context:get_property("sentence_maker_context") end
  local ok, text = pcall(function()
    local parts, n = {}, 0
    for _, r in env.engine.context.commit_history:iter() do -- latest first
      table.insert(parts, 1, r.text)
      n = n + utf8.len(r.text)
      if n >= 2 * env.context_max then break end
    end
    return table.concat(parts)
  end)
  return ok and text or ""
end

-- The text of the candidates picked in the segments before `seg` and not committed yet (the user picks a
-- long input's words one at a time): it goes on from the commit history.
local function picked_before(env, seg)
  if seg.start == 0 then return "" end
  local ok, text = pcall(function()
    local parts = {}
    for _, s in ipairs(env.engine.context.composition:toSegmentation():get_segments()) do
      if s._end <= seg.start then
        local c = s:get_selected_candidate()
        if c then parts[#parts + 1] = c.text end
      end
    end
    return table.concat(parts)
  end)
  return ok and text or ""
end

local function last_chars(text, n)
  local len = utf8.len(text) or 0
  if len <= n then return text end
  return text:sub((utf8.offset(text, len - n + 1)))
end

-- The context window for this history: the previous window plus what was committed after it. When that
-- is longer than context_max, it drops its first context_max - context_min characters (where the shadow
-- trunk starts, see reset_memo); when even that is too long, or the previous window is no longer in the
-- history, the window restarts from the last context_min characters.
local function window(env, hist)
  local old = env.root and env.root.text
  if old and old ~= "" then
    local start, from = nil, 1
    while true do -- the latest occurrence
      local i = hist:find(old, from, true)
      if not i then break end
      start, from = i, i + 1
    end
    if start then
      local w = hist:sub(start)
      local n, d = utf8.len(w), env.context_max - env.context_min
      if n <= env.context_max then return w end
      if n - d <= env.context_max then return w:sub((utf8.offset(w, d + 1))) end
    end
  end
  return last_chars(hist, env.context_min)
end

-- Reading the user dictionary. With a long-used user dictionary (41,957 entries) more than half of the slowest 1%
-- of keystrokes went to it when the translator gave the user words: every position was queried with the user
-- dictionary, then again without it for the dictionary's weights (20-key queries: p99 119 ms, 61 in a clean user
-- directory). Instead each position is queried once without it (plain_words), and the user's words are looked up
-- here by their syllables, along the cuts the engine made (user_matches).
-- user_entry: the user's words spelled exactly `key` (syllables, each followed by a space), remembered until the
-- user dictionary changes: "text<TAB>weight<TAB>..." or false, and whether longer words begin so. The weight is
-- the one the translator gives a user word: the entry's less 1 (seen on every one of 60 words, librime 1.10).
-- Entries come in the dictionary's order, the ones spelled exactly `key` first. Kept as strings in two tables:
-- the Lua plugin collects all garbage several times a keystroke, and every object more costs time at each (the
-- whole dictionary as tables: 90 ms a keystroke).
local function user_entry(env, key)
  local words = env.ucache[key]
  if words == nil then
    local parts, deeper = {}, false
    env.mem:user_lookup(key, true)
    for e in env.mem:iter_user() do
      if e.custom_code ~= key then deeper = true; break end
      if e.commit_count >= 0 then
        parts[#parts + 1] = e.text
        parts[#parts + 1] = ("%.4f"):format(e.weight - 1.0)
      end
    end
    words = #parts > 0 and table.concat(parts, "\t") or false
    if env.ucount >= 5000 then env.ucache, env.udeep, env.ucount = {}, {}, 0 end
    env.ucache[key], env.udeep[key], env.ucount = words, deeper, env.ucount + 1
  end
  return words, env.udeep[key]
end

-- Learning a correction. The engine writes into the user dictionary only what its own translator gave (librime's
-- Memory::OnCommit): the words picked one after another become one user word, and a candidate of another
-- translator ends such a row unlearned. Correcting a wrong sentence, a user picks the right first word or two and
-- then takes our sentence for the rest; the engine learned only those words, mostly ones the dictionary has, which
-- weigh as its entry anyway (user_floor), and the correction was lost. So when our sentence ends such a row, the
-- whole row is written into the user dictionary as one word, spelled by the syllables of its parts, as the engine
-- writes a row of its own (one commit). A sentence of ours committed as it is, no word picked before it, is not
-- learned, as before. The engine takes back what a commit taught when BackSpace follows it at once (within 3
-- seconds), by discarding the transaction of the user dictionary it began at that commit. The row is worked out at
-- the commit, before the engine's translators see it, and written once the commit is over (the context's update
-- that clears it): into that same transaction, so the BackSpace takes it back with the engine's own learning.

-- The plugin's Memory objects and that transaction. Every Memory of librime-lua is one of the engine's too: at a
-- commit it begins a new transaction (committing the one open), at an unhandled key it commits it or, for BackSpace,
-- discards it, and when it is destroyed it commits it. One made after the engine's translators runs after theirs at
-- a commit, and one left to the collector is destroyed whenever the collector runs: either commits the engine's
-- transaction before the BackSpace can discard it, so the BackSpace would take nothing back, the engine's own
-- learning included (librime 1.18.0). So the Memory objects that live through a commit are those made at start,
-- before the engine's translators (sentence_maker is the schema's first translator); one made while typing
-- (env.mem, made again after the dictionary changes, see lattice) is let go, by `disconnect`, when the next commit
-- begins.

-- The spelling ("a b ", syllables each followed by a space, as the user dictionary keys words) of the dictionary's
-- word `text` over all of `keys`, from the translator without the user dictionary; nil when it has no such word.
local function spell(env, mem, keys, text, tags)
  local sg = Segment(0, #keys)
  sg.tags = tags
  local n = 0
  for c in candidates(env.plain, keys, sg) do
    if c._end - c.start < #keys then break end -- (the longest come first)
    if c.text == text then
      local ph = c:get_genuine():to_phrase()
      local syls = ph and mem:decode(ph.code)
      if syls and #syls > 0 then return table.concat(syls, " ") .. " " end
    end
    n = n + 1
    if n > env.max_words then break end
  end
end

-- How often the user dictionary's `text` spelled `key` was committed (below 0: deleted); nil when it has none.
local function user_commits(mem, key, text)
  mem:user_lookup(key, false)
  for e in mem:iter_user() do
    if e.text == text then return e.commit_count end
  end
end

local function learn(env, ctx)
  local shown = env.shown
  env.to_learn = nil
  if not shown then return end
  local ok, err = pcall(function()
    local segs = ctx.composition:toSegmentation():get_segments()
    local n, input = #segs, ctx.input
    local last = segs[n]
    if n < 2 or last.start ~= shown.start or input:sub(last.start + 1, last._end) ~= shown.input then return end
    local c = last:get_selected_candidate()
    c = c and c:get_genuine()
    if not c or c.text ~= shown.text or c.type ~= "sentence" or c:to_phrase() then return end -- not our sentence
    local mem = env.mem0
    local texts, codes = {}, {}
    for i = n - 1, 1, -1 do -- the words picked before it, back to where the engine's row would begin
      local s = segs[i]
      if s.status == "kConfirmed" then break end
      local p = s:get_selected_candidate()
      local g = p and p:get_genuine()
      local ph = g and g:to_phrase()
      if not ph then break end
      local code
      if g.type == "user_phrase" then
        local syls = mem:decode(ph.code)
        code = #syls > 0 and table.concat(syls, " ") .. " " or nil
        if code and (user_commits(mem, code, g.text) or -1) < 0 then code = nil end
      else
        code = spell(env, mem, input:sub(s.start + 1, s._end), g.text, s.tags)
      end
      if not code then break end
      table.insert(texts, 1, g.text)
      table.insert(codes, 1, code)
    end
    if #texts == 0 then return end -- nothing picked before it: not a correction
    for _, w in ipairs(shown.words) do
      local code = w[4] or spell(env, mem, shown.input:sub(w[1] + 1, w[2]), w[3], shown.tags)
      if not code then return end
      texts[#texts + 1] = w[3]
      codes[#codes + 1] = code
    end
    local e = DictEntry()
    e.text, e.custom_code = table.concat(texts), table.concat(codes)
    env.to_learn = e
  end)
  if not ok then log.error("sentence_maker: learning a correction: " .. tostring(err)) end
end

-- A commit begins (before the engine's translators see it): the Memory objects made while typing are let go.
-- Letting one go commits the transaction still open, as the engine's own Memory does next anyway.
local function settle(env)
  for _, m in ipairs(env.stale or {}) do m:disconnect() end
  env.stale = {}
  if env.mem and env.mem ~= env.mem0 then
    env.mem:disconnect()
    env.mem = env.mem0
  end
end

-- The session ends. What holds the user dictionary open is let go here and collected at once: the translator
-- with the user dictionary (env.words; env.english may be one too) and the Memory objects (env.mem0, env.mem and
-- those settle has not let go yet). Left to the collector they stay for a while after the session, and librime's
-- sync, which runs right after the frontend has ended every session, cannot open the user dictionary then
-- (LevelDB: lock already held by process), so the user dictionary is not synced. Runs once a session.
function M.fini(env)
  for _, c in ipairs(env.user_notifiers or {}) do c:disconnect() end
  if env.mem0 and env.mem0.disconnect then
    settle(env)
    env.mem0:disconnect()
  end
  -- (a translator's memorize callback released by the collector crashed it: let go here, before the collection)
  for _, t in pairs({ env.words, env.english }) do pcall(function() t:set_memorize_callback() end) end
  env.user_notifiers, env.mem, env.mem0, env.stale = nil, nil, nil, nil
  env.words, env.plain, env.english = nil, nil, nil
  collectgarbage("collect")
end

-- Whether a syllable as typed (a token of the translator's preedit) is spelled out, as spelled_out judges the
-- main translator's candidates: it has a vowel letter once written as the schema shows it. The
-- translator without the user dictionary has no preedit_format, so its tokens are the keys as typed (小鹤双拼 hs for
-- hong, which has no vowel letter); the schema's translator/preedit_format writes them out (hong). Remembered per
-- token.
local function spelled(env, t)
  local v = env.tok_plain[t]
  if v == nil then
    local shown = env.preedit_format and env.preedit_format:apply(t, true) or t
    v = shown:find("[aeiouv]") ~= nil
    env.tok_plain[t] = v
  end
  return v
end

-- spelled_out for the tokens of the translator without the user dictionary, judged by spelled.
-- A completion that is longer than what was typed: since librime 1.11.2, rime-ice's enable_word_completion offers
-- words of more than 4 syllables after their first syllables (翻炒几下 -> 翻炒几下即可). In the lattice it would add
-- characters the user never typed to the sentence: on 1.17.0 it changed the first candidate of 11 of the 2000 web
-- test sentences (7 made longer than typed; 8 right on 1.10 became wrong, 1 the other way). Without these words the
-- first candidates on 1.17.0 and 1.18.0 equal 1.10's (web 2000 / 2000, chat 1999 / 2000, the other one now right).
-- Before 1.11.2 a completion only finished the last syllable being typed, one character a syllable; those stay.
local function overlong(c)
  if c.type ~= "completion" then return false end
  local n = 0
  for _ in c.preedit:gmatch("[^%s']+") do n = n + 1 end
  return utf8.len(c.text) > n
end

local function spelled_out_keys(env, preedit, at_end)
  local tokens = {}
  for t in preedit:gmatch("[^%s']+") do tokens[#tokens + 1] = t end
  local full_after = false
  for i = #tokens, 1, -1 do
    local abbreviated = not spelled(env, tokens[i])
    if abbreviated and (full_after or not at_end) then return false end
    if not abbreviated then full_after = true end
  end
  return true
end

function M.init(env)
  -- The collector of the engine's one Lua state (shared with every other Lua script of the schema). Lua 5.4's
  -- default (incremental, pause 200, stepmul 100) lets the heap double before a cycle starts, and the cycle's last
  -- step, which cannot be split, took 50-90 ms on Luna Pinyin's heap of about 100 MiB: 25-31 of the first 100 web
  -- test cases' 2286 keys went over 100 ms. Starting at 1.5 times the heap and collecting twice as fast removes
  -- them (p99 101.5 -> 74.5 ms, heap peak 106 -> 77 MiB) and leaves rime-ice as it was (p99 60.0 -> 59.7 ms, heap
  -- 48 MiB), with the same menus; generational mode is 6-10 ms lower on Luna's p99 but adds 18.5 MiB on rime-ice.
  -- Under LuaJIT (Lua 5.1's collector, which has no "incremental" option and would stop the sentence maker here)
  -- the collector keeps its default.
  if not jit then collectgarbage("incremental", 150, 200) end
  local config = env.engine.schema.config
  local ns = env.name_space:gsub("^%*", "")
  local file = config:get_string(ns .. "/model") or "pinyinlm.safetensors"
  local path, in_shared = M.resolve(file)
  env.model, env.broken = shared[path], nil
  if not env.model then
    local err
    -- the kernel cache sits next to the model, or in the user directory for a model in the shared one
    local cache = in_shared and rime_api.get_user_data_dir() .. "/" .. file .. ".cache" or path .. ".cache"
    env.model, err = charmodel.load(path, { cache = cache, pair = true })
    if not env.model then
      -- Without the model nothing may be typed with this schema: Rime itself goes on without a component that
      -- failed, and the user would take the engine's own candidates for PinyinLM's. M.func then shows this message
      -- as the only candidate, and the ranking filter drops the engine's.
      env.broken = "PinyinLM 未加载，模型文件打不开：" .. tostring(err)
      log.error("sentence_maker: " .. tostring(err))
      return
    end
    shared[path] = env.model
  end
  env.beam = config:get_int(ns .. "/beam") or 5
  env.expand = config:get_int(ns .. "/expand") or 10
  env.lambda = config:get_double(ns .. "/lambda") or 0.4
  env.word_penalty = config:get_double(ns .. "/word_penalty") or 10.0
  -- Lesser readings. The model sees characters, not the keys typed: a character whose rare reading shares its
  -- keys with a common character (解 read xie beside 写, 都 read du beside 读) scores by its common use and takes
  -- that character's place. The dictionary knows the reading typed and weighs the rare one low, but its weight
  -- enters a sentence's score times lambda only; such a character is charged the full difference to its
  -- commonest reading's weight.
  env.reading_share = config:get_double(ns .. "/reading_share") or 1.0
  if env.reading_share <= 0 then env.reading_share = nil end
  env.user_bonus = config:get_double(ns .. "/user_bonus")
  if env.user_bonus and env.user_bonus < 0 then env.user_bonus = nil end
  -- User words. Rime gives a word that is in the user dictionary in place of the dictionary's entry, with a weight
  -- from how often the user committed it, far below the dictionary's for a common word; picking a word piece by
  -- piece makes the pieces user words too, and a common character among them then lost to its homophones in
  -- every sentence. A second translator without the user dictionary tells the dictionary's weight, which such a
  -- word keeps as its floor (its settings are the main translator's, written into the schema's configuration in
  -- memory). The bonus over the most common word (3, given to every user word before) is off by default: on top
  -- of a long-time user's dictionary it gave a word picked once 87.9% against 87.8% without it, at 24 more broken
  -- chat and 10 more broken web dev cases; with it, single characters (mostly such pieces) are left out.
  -- A word the user made up (a name, a term) is two characters the LM finds very unlikely after one another, far
  -- more so than any weight makes up for, so it would not come out again even after the user picked it: for a
  -- user word of two or more characters the dictionary lacks, no character scores below user_lm_floor. Tuned on
  -- top of a long-time user's own dictionary: -3 let the two-character fragments that everyday typing leaves in
  -- it break 2% of ordinary sentences, -5 0.4%, and a coined word picked once still comes out 93% of the time.
  if config:get_bool(ns .. "/user_floor") ~= false then
    for _, k in ipairs({ "dictionary", "prism", "packs" }) do
      local v = config:get_item("translator/" .. k)
      if v then config:set_item(ns .. "_dict/" .. k, v) end
    end
    config:set_bool(ns .. "_dict/enable_user_dict", false)
    env.plain = Component.Translator(env.engine, "", "script_translator@" .. ns .. "_dict")
  end
  env.user_lm_floor = config:get_double(ns .. "/user_lm_floor") or -5.0
  local occ_config = config:get_string(ns .. "/opencc")
  if occ_config and occ_config ~= "" then
    local ok, o = pcall(Opencc, occ_config)
    if ok and o then occ = o
    else log.error("sentence_maker: OpenCC configuration " .. occ_config .. " could not be loaded: " .. tostring(o)) end
  end
  -- The user's own dictionaries (own_words: dictionary files in the user directory, such as the mydict a rime-ice
  -- user mounts in import_tables). The engine's candidates do not say which table a word comes from, so a word the
  -- user added to the dictionary was scored like any other: a coined one, two characters never seen together,
  -- came out first in 2.3% of 2000 cases (rime-ice alone 31.3%, as the only word over its keys). Its words of two
  -- or more characters count as user words, with the LM floor. Read once, at start.
  local own = config:get_list(ns .. "/own_words")
  if own and own.size > 0 then
    env.own = {}
    for i = 0, own.size - 1 do
      local f = own:get_value_at(i).value
      local path = M.resolve(f)
      local fh = io.open(path)
      if fh then
        local body = false -- the entries follow the YAML header's "..."
        for raw in fh:lines() do
          local line = raw:gsub("\r$", "")
          if body then
            local text = line:match("^([^#\t][^\t]*)")
            if text and (utf8.len(text) or 0) >= 2 then env.own[T(text)] = true end
          elseif line == "..." then
            body = true
          end
        end
        fh:close()
      else
        log.warning("sentence_maker: no own_words file " .. path)
      end
    end
  end
  -- The Memory made at start (see settle), which learn writes with and user_entry reads with until env.mem is made
  -- again.
  local user_table = config:get_bool(ns .. "/user_table") ~= false
  local learn_corrections = config:get_bool(ns .. "/learn_corrections") ~= false
  if env.plain and (user_table or learn_corrections) then
    local ok, mem = pcall(Memory, env.engine, env.engine.schema)
    if ok and mem then
      env.mem0, env.stale = mem, {}
      if mem.disconnect then
        env.user_notifiers = { env.engine.context.commit_notifier:connect(function() settle(env) end) }
      end
    else
      log.error("sentence_maker: no Memory, user_table and learn_corrections are off")
    end
  end
  -- The user dictionary read directly (see user_entry). Its object counts the commits (the tick its weights decay
  -- by) from when it is made, in a librime whose user dictionary objects do not share that count, so it is made
  -- again whenever the dictionary changes: a commit, a word deleted from it, the BackSpace that takes the last
  -- commit back (an unhandled key).
  if env.mem0 and user_table then
    env.mem = env.mem0
    env.user_loose = config:get_int(ns .. "/user_loose") or 50
    env.ucache, env.udeep, env.ucount = {}, {}, 0
    env.syl_of, env.syl_done = {}, {} -- what a typed syllable can be: token -> syllables; whether all are known
    env.tok_plain = {}
    env.learned, env.learned_n = {}, 0 -- candidates decoded: preedit -> text -> true
    env.preedit_memo, env.ids_memo, env.memo_n = {}, {}, 0 -- what plain_words works out from a preedit, a text
    local format = config:get_list("translator/preedit_format")
    if format and format.size > 0 then
      env.preedit_format = Projection()
      env.preedit_format:load(format)
    end
    local ctx, dirty = env.engine.context, function() env.user_dirty = true end
    env.user_notifiers = env.user_notifiers or {}
    for _, n in ipairs({ ctx.commit_notifier, ctx.delete_notifier, ctx.unhandled_key_notifier }) do
      table.insert(env.user_notifiers, n:connect(dirty))
    end
  end
  if env.mem0 and learn_corrections then -- (see learn)
    local ctx = env.engine.context
    env.learn = true
    env.user_notifiers = env.user_notifiers or {}
    table.insert(env.user_notifiers, ctx.commit_notifier:connect(function(c) learn(env, c) end))
  end
  env.min_keys = config:get_int(ns .. "/min_keys") or 1
  env.max_words = config:get_int(ns .. "/max_words") or 100
  env.lookahead = config:get_int(ns .. "/lattice_lookahead") or 20
  env.lookahead_trim = config:get_bool(ns .. "/lattice_lookahead_trim") ~= false
  env.context_min = config:get_int(ns .. "/context_min") or 20
  env.context_max = config:get_int(ns .. "/context_max") or 32
  env.background = config:get_int(ns .. "/background_steps") or 4
  env.max_steps = config:get_int(ns .. "/max_steps") or 8
  env.bare_steps = config:get_int(ns .. "/bare_steps")
  env.long_keys = config:get_int(ns .. "/long_keys") or 64
  env.long_steps = config:get_int(ns .. "/long_steps") or 4
  env.pair_cost = config:get_double(ns .. "/pair_cost") or 1.3
  env.depth = (env.model.context or math.huge) - 1 -- deepest state the model was trained to score from
  env.shift = math.min(config:get_int(ns .. "/window_shift") or 32, env.depth)
  local carry = config:get_bool(ns .. "/carry_over")
  env.carry_over = carry == nil or carry
  env.rank_pool = config:get_int(ns .. "/rank_pool") or 20
  env.rank_top = config:get_int(ns .. "/rank_top") or 5
  env.emoji_at = config:get_int(ns .. "/emoji_at") or 5
  env.rank_steps = config:get_int(ns .. "/rank_steps") or 0
  env.score_steps = config:get_int(ns .. "/score_steps") or 4
  -- the word ranking runs when the schema's filters include this module's ranking filter
  local filter = "lua_filter@*" .. ns .. "*rank"
  for i = 0, (config:get_list_size("engine/filters") or 0) - 1 do
    local f = config:get_string("engine/filters/@" .. i) or ""
    if f:sub(1, #filter) == filter then env.rank = true end
  end
  env.words = Component.Translator(env.engine, "", "script_translator@translator")
  -- English words (see "English words" at M.func)
  local english = config:get_string(ns .. "/english")
  if english then env.english = Component.Translator(env.engine, "", english) end
  -- These two are the schema's own translators made a second time, each one of the engine's Memory objects too
  -- (see settle): at a commit each would learn the words picked as the schema's own does, counting every word
  -- twice, its copy written before the engine's transaction began and so kept after the BackSpace. They learn
  -- nothing.
  for _, t in pairs({ env.words, env.english }) do -- (librime-lua since 2024-05: set_memorize_callback)
    pcall(function() t:set_memorize_callback(function() return true end) end)
  end
  -- Banned phrases (banned: a file in the user directory, a phrase a line, # starts a comment): no sentence
  -- contains one, and the ranking filter takes a candidate that is one out of the menu.
  M.banned, env.banned, env.banned_bytes = {}, nil, 0
  local banned = config:get_string(ns .. "/banned")
  if banned then
    local path = M.resolve(banned)
    local f = io.open(path)
    if f then
      env.banned = {}
      for line in f:lines() do
        local phrase = line:gsub("#.*", ""):gsub("^%s+", ""):gsub("%s+$", "")
        if phrase ~= "" and not M.banned[phrase] then
          M.banned[phrase] = true
          env.banned[#env.banned + 1] = phrase
          if #phrase > env.banned_bytes then env.banned_bytes = #phrase end
        end
      end
      f:close()
    else
      log.warning("sentence_maker: no banned file " .. path)
    end
  end
  env.root, env.memo, env.memo_size, env.steps, env.computed = nil, {}, 0, 0, 0
  -- A composition cleared without a commit leaves the context as it was, so the memo would keep the states of
  -- every input typed since: the next one rarely reuses them, and the collector marks all of them at every cycle
  -- (without a context, 4000 states of earlier inputs took a key from 34 to 47-65 ms). M.func then drops them.
  local ctx = env.engine.context
  env.user_notifiers = env.user_notifiers or {}
  table.insert(env.user_notifiers, ctx.update_notifier:connect(function(c)
    if not c:is_composing() then env.cleared = true end
    local e = env.to_learn -- (see learn)
    if e then
      env.to_learn = nil
      local ok, err = pcall(function() env.mem0:update_userdict(e, 1, "") end)
      if not ok then log.error("sentence_maker: learning a correction: " .. tostring(err)) end
    end
  end))
  -- evaluation: the context comes from the session, timings go to a log
  env.context_property = os.getenv("SENTENCE_MAKER_CONTEXT_PROPERTY") ~= nil
  -- evaluation: every input starts from nothing computed, as the first input of a fresh engine does, so that a
  -- case's result does not depend on which cases were typed before it in the same process
  env.isolate = (os.getenv("SENTENCE_MAKER_ISOLATE") or "") ~= ""
  local logfile = os.getenv("SENTENCE_MAKER_LOG")
  if logfile then env.log = io.open(logfile, "a") end
  local timing = config:get_string(ns .. "/timing_log") -- for a device where no environment can be set
  if timing and timing ~= "" then env.timing = io.open(rime_api.get_user_data_dir() .. "/" .. timing, "a") end
end

-- Memo node for `text` (the sentence so far, token ids `ids`, `n` characters) in `memo`: the model state
-- after its last character. The root "" is the state after the context. Missing nodes are built from the
-- longest memoized prefix, at most `limit` of them (nil when that is not enough). Returns the node and
-- the number of model steps.
local function grow(env, memo, text, ids, n, limit)
  local node = memo[text]
  if node then return node, 0 end
  local prefixes, t, j = {}, text, n
  while not memo[t] do
    prefixes[j] = t
    t = t:sub(1, utf8.offset(t, -1) - 1)
    j = j - 1
  end
  node = memo[t]
  local k = math.min(n, j + math.max(limit, 0)) -- the states computed: as many as the steps allow
  local states = {}
  node = env.model:extend_chain(node, ids, j + 1, k, states)
  for i = j + 1, k do memo[prefixes[i]] = states[i] end
  if k < n then return nil, k - j end
  return node, k - j
end

-- Characters of context plus hypothesis left out of the window of a state after T of them (see the top).
local function window_start(env, T)
  if T <= env.depth then return 0 end
  return env.shift * math.ceil((T - env.depth) / env.shift)
end

-- As grow, in the main memo, for a state in the window that leaves out the first o > 0 characters of
-- context plus text: its nodes are memoized under "\0" .. o .. "\0" .. the part of the text inside the
-- window (so hypotheses that differ only before the window share them), the window's base (<|start|> and
-- the context's characters inside the window) under "\0" .. o .. "\0".
local function grow_window(env, o, text, ids, n, limit)
  local skip = o - env.clen -- characters of text before the window (< 0: it starts inside the context)
  local lo = skip > 0 and skip or 0
  local memo, tag = env.memo, "\0" .. o .. "\0"
  local inside = lo > 0 and text:sub((utf8.offset(text, lo + 1))) or text
  local node = memo[tag .. inside]
  if node then return node, 0 end
  local prefixes, t, j = {}, inside, n
  while j > lo and not memo[tag .. t] do
    prefixes[j] = t
    t = t:sub(1, utf8.offset(t, -1) - 1)
    j = j - 1
  end
  local steps = 0
  node = memo[tag .. t] -- (t == "": the base)
  if not node then
    local cids = env.context_ids
    steps = 1 + (skip < 0 and -skip or 0)
    if steps > limit then return nil, 0 end
    node = env.model:root()
    node = env.model:extend_chain(node, cids, #cids + skip + 1, #cids)
    memo[tag] = node
  end
  local k = math.min(n, j + math.max(limit - steps, 0)) -- the states computed: as many as the steps allow
  local states = {}
  node = env.model:extend_chain(node, ids, j + 1, k, states)
  for i = j + 1, k do memo[tag .. prefixes[i]] = states[i] end
  steps = steps + (k - j)
  if k < n then return nil, steps end
  return node, steps
end

-- nil once this keystroke's search has used up its `max_steps` (what was built so far stays memoized,
-- so later keystrokes go on from there)
local function state_of(env, text, ids, n)
  local o = window_start(env, env.clen + n)
  local limit = math.floor(env.limit - env.steps + 1e-9) -- (steps of pairs count pair_cost / 2 each)
  local node, steps
  if o == 0 then
    node, steps = grow(env, env.memo, text, ids, n, limit)
  else
    node, steps = grow_window(env, o, text, ids, n, limit)
  end
  env.memo_size = env.memo_size + steps
  env.steps, env.computed = env.steps + steps, env.computed + steps
  return node
end

-- The memoized state for `text` (n characters), or nil.
local function memo_node(env, text, n)
  local o = window_start(env, env.clen + n)
  if o == 0 then return env.memo[text] end
  local skip = o - env.clen
  return env.memo["\0" .. o .. "\0" .. (skip > 0 and text:sub((utf8.offset(text, skip + 1))) or text)]
end

-- Two states at once ---------------------------------------------------------------------------------
-- The model computes two states in one pass (charmodel.lua, model:extend2 / model:scores2, bit-identical
-- to two single steps), which takes about 1.3 times a single step (4x384: 11.9 ms against 2 x 9.0 ms for
-- extend + first score). So the search collects, per position, the states its hypotheses need and the
-- states of their words' later characters, in the order the one-at-a-time search would compute them,
-- and computes them two at a time. Against max_steps a pair counts pair_cost steps: 1.3, its time; with
-- 2 the keystroke computes exactly the states the one-at-a-time search would.
-- A state and its child also share a pass (model:extend_chain): chains (a context, a trunk, a prefix grown
-- character by character) go two states a pass, and where run_plan has only one state ready it computes its
-- child with it. The steps are counted as before (run_plan by its pairs of ready states), so the same states
-- are computed and only the time changes.

-- Appends to plan the missing states of the main memo up to `text` (n characters, token ids `ids`), in the
-- order grow would compute them, and marks `text` as one the search scores. False for a state in a later
-- window: planning stops there, and the rest is computed one at a time, in order (grow_window builds a
-- window's base in one go).
local function plan_state(env, plan, text, ids, n)
  if window_start(env, env.clen + n) > 0 then return false end
  local memo, planned = env.memo, plan.planned
  plan.scored[text] = true
  if memo[text] or planned[text] then return true end
  local pre, t, j = {}, text, n
  while not (memo[t] or planned[t]) do
    pre[j] = t
    t = t:sub(1, utf8.offset(t, -1) - 1)
    j = j - 1
  end
  for i = j + 1, n do
    plan[#plan + 1] = { key = pre[i], parent = i == j + 1 and t or pre[i - 1], token = ids[i] }
    planned[pre[i]] = true
  end
  return true
end

-- The passes for the first n entries of plan: lists of one or two entries, each after its parent's pass;
-- the entries with the longest chains below them go first, two at a time.
local function schedule(plan, n)
  local index, kids, height, ready = {}, {}, {}, {}
  for i = 1, n do index[plan[i].key], kids[i] = i, {} end
  for i = 1, n do
    local p = index[plan[i].parent]
    if p then local k = kids[p]; k[#k + 1] = i else ready[#ready + 1] = i end
  end
  for i = n, 1, -1 do -- (children come after their parent)
    local h = 0
    for _, k in ipairs(kids[i]) do if height[k] > h then h = height[k] end end
    height[i] = h + 1
  end
  local passes = {}
  while #ready > 0 do
    table.sort(ready, function(a, b)
      if height[a] ~= height[b] then return height[a] > height[b] end
      return a < b
    end)
    local pass = { table.remove(ready, 1) }
    if #ready > 0 then pass[2] = table.remove(ready, 1) end
    passes[#passes + 1] = pass
    for _, i in ipairs(pass) do
      for _, k in ipairs(kids[i]) do ready[#ready + 1] = k end
    end
  end
  return passes
end

-- As schedule, for computing the passes: where only one entry is ready, its child with the longest chain below
-- it goes into the same pass (the model computes a state and its child in one pass, Model:extend_chain).
-- The steps are still counted by schedule's passes, so the states computed are the same.
local function schedule_chained(plan, n)
  local index, kids, height, ready = {}, {}, {}, {}
  for i = 1, n do index[plan[i].key], kids[i] = i, {} end
  for i = 1, n do
    local p = index[plan[i].parent]
    if p then local k = kids[p]; k[#k + 1] = i else ready[#ready + 1] = i end
  end
  for i = n, 1, -1 do
    local h = 0
    for _, k in ipairs(kids[i]) do if height[k] > h then h = height[k] end end
    height[i] = h + 1
  end
  local function by_height(a, b)
    if height[a] ~= height[b] then return height[a] > height[b] end
    return a < b
  end
  local passes = {}
  while #ready > 0 do
    table.sort(ready, by_height)
    local first = table.remove(ready, 1)
    local pass = { first }
    if #ready > 0 then
      pass[2] = table.remove(ready, 1)
    elseif #kids[first] > 0 then
      table.sort(kids[first], by_height)
      pass[2], pass.chained = kids[first][1], true
    end
    passes[#passes + 1] = pass
    for _, i in ipairs(pass) do
      for _, k in ipairs(kids[i]) do if k ~= pass[2] then ready[#ready + 1] = k end end
    end
  end
  return passes
end

local function cost(env, passes)
  local c = 0
  for _, pass in ipairs(passes) do c = c + (pass[2] and env.pair_cost or 1) end
  return c
end

-- A plan for this keystroke's search, or nil when no step is left.
local function new_plan(env)
  if env.limit - env.steps < 1 then return nil end
  return { planned = {}, scored = {} }
end

-- Computes as much of plan, from its start, as the keystroke's steps allow; then the rest of the last
-- layer of the new states the search scores, two at a time.
local function run_plan(env, plan)
  if not plan then return end
  local left = env.limit - env.steps
  local n, passes = 0, {}
  while n < #plan do -- (the cost only grows with n)
    local p = schedule(plan, n + 1)
    if cost(env, p) > left + 1e-9 then break end
    n, passes = n + 1, p
  end
  if n == 0 then return end
  local m, memo = env.model, env.memo
  local two = {}
  for _, pass in ipairs(schedule_chained(plan, n)) do
    local a, b = plan[pass[1]], plan[pass[2]]
    if pass.chained then
      two[1], two[2] = a.token, b.token
      local states = {}
      m:extend_chain(memo[a.parent], two, 1, 2, states)
      memo[a.key], memo[b.key] = states[1], states[2]
    elseif b then
      memo[a.key], memo[b.key] = m:extend2(memo[a.parent], a.token, memo[b.parent], b.token)
    else
      memo[a.key] = memo[a.parent]:extend(a.token)
    end
  end
  env.memo_size, env.computed = env.memo_size + n, env.computed + n
  env.steps = env.steps + cost(env, passes)
  local todo = {}
  for i = 1, n do
    if plan.scored[plan[i].key] then todo[#todo + 1] = memo[plan[i].key] end
  end
  for i = 1, #todo - 1, 2 do m:scores2(todo[i], {}, todo[i + 1], {}) end
end

-- A trunk is a text whose model states are computed as far as `text` goes: state (after its last
-- character; after the start token for "", nil before the start token has run) and memo (continuation
-- text -> node, as in grow) or nil.

-- Moves `trunk` toward `target`, which starts with trunk.text: first to the longest continuation in its
-- memo, then at most `limit` model steps. Returns the new trunk (without memo) and the steps taken.
local function extend(env, trunk, target, limit)
  local m = env.model
  local text, st = trunk.text, trunk.state
  if trunk.memo and st then
    local t = target:sub(#text + 1)
    while t ~= "" and not trunk.memo[t] do t = t:sub(1, utf8.offset(t, -1) - 1) end
    local node = trunk.memo[t]
    if node then text, st = text .. t, node end
  end
  local steps = 0
  if not st then
    if limit < 1 then return { text = text }, 0 end
    st, steps = m:root(), 1
  end
  local ids, done = m:encode(target), utf8.len(text)
  if done < #ids and steps < limit then -- as many states as the steps allow, two a pass
    local k = math.min(#ids - done, math.ceil(limit - steps))
    st = m:extend_chain(st, ids, done + 1, done + k)
    done, steps = done + k, steps + k
  end
  if done < #ids then text = target:sub(1, utf8.offset(target, done + 1) - 1) else text = target end
  return { text = text, state = st }, steps
end

-- A fresh memo whose root holds `context`. Its states come from the old root when the context only grew
-- (text was committed or picked; the committed sentence is usually memoized already, and what was
-- memoized after a picked word is kept), or from the shadow trunk
-- when the window moved on to it. The shadow trunk is the window without its first context_max -
-- context_min characters: where the next window starts once this one overflows. Spare steps of cheap
-- keystrokes compute it in the background (see background), so moving on costs no burst of steps.
local function reset_memo(env, context)
  local root, sh = env.root, env.shadow
  local trunk
  if root and context:sub(1, #root.text) == root.text then
    trunk = { text = root.text, state = root.state, memo = env.memo }
  elseif sh and context:sub(1, #sh.text) == sh.text then
    trunk = sh
  else
    trunk = { text = "" }
  end
  local t, steps = extend(env, trunk, context, math.huge)
  env.steps, env.computed = env.steps + steps, env.computed + steps
  local memo, size = { [""] = t.state }, 1
  local grown = trunk.memo and context:sub(#trunk.text + 1) or ""
  if grown ~= "" then -- what was memoized after the text the context grew by (a picked word) stays
    for k, node in pairs(trunk.memo) do
      if #k > #grown and k:sub(1, #grown) == grown then
        memo[k:sub(#grown + 1)], size = node, size + 1
      end
    end
  end
  env.root = { text = context, state = t.state }
  env.memo, env.memo_size = memo, size
  env.clen, env.context_ids = utf8.len(context), env.model:encode(context)
  local d = env.context_max - env.context_min
  if utf8.len(context) > d then
    local target = context:sub((utf8.offset(context, d + 1)))
    if trunk == sh or not sh or target:sub(1, #sh.text) ~= sh.text then sh = { text = "" } end
    sh.target = target
    env.shadow = sh
  else
    env.shadow = nil
  end
end

-- A keystroke that ran fewer than `background` model steps spends the rest, first, once the best sentence
-- comes within window_shift / 2 characters of the end of its window, on the next window along it (whose
-- states would otherwise all be missing when the sentence gets there); then on the shadow trunk: first up
-- to its target, then along the current best sentence, which is most likely what gets committed next.
-- Returns the steps taken.
local function background(env, best)
  local cap = env.bare and env.bare_steps and math.min(env.background, env.bare_steps) or env.background
  local sh, budget = env.shadow, math.floor(cap - env.steps + 1e-9)
  if budget <= 0 then return 0 end
  local used = 0
  if best and env.depth < math.huge then
    local o = window_start(env, env.clen + best.n + math.floor(env.shift / 2))
    if o > 0 and o <= env.clen + best.n then -- (with window_shift > 2/3 of the depth it can start past the end)
      local _, k = grow_window(env, o, best.text, best.ids, best.n, budget)
      env.memo_size, used = env.memo_size + k, k
    end
  end
  if not sh or used >= budget then return used end
  if sh.text ~= sh.target then
    local t, k = extend(env, sh, sh.target, budget - used)
    used = used + k
    t.target = sh.target
    env.shadow, sh = t, t
  end
  if sh.text == sh.target and best and used < budget then
    if not sh.memo then sh.memo, sh.size = { [""] = sh.state }, 1 end
    -- (only as far as a context can reach: the next window is at most context_max characters)
    local n = math.min(best.n, env.context_max - utf8.len(sh.text))
    if sh.size < MEMO_LIMIT and n > 0 then
      local text = n < best.n and best.text:sub(1, utf8.offset(best.text, n + 1) - 1) or best.text
      local _, k = grow(env, sh.memo, text, best.ids, n, budget - used)
      sh.size, used = sh.size + k, used + k
    end
  end
  return used
end

-- A word's syllables as the engine segmented them (its preedit, e.g. "n g shang"): an abbreviated
-- syllable (consonants only) is accepted only in a run that reaches the end of the input, where the user
-- may still be typing. Abbreviations in the middle would let a trailing letter re-segment the whole
-- input (chuang -> c huang), which costs model steps for hypotheses that are almost never right.
local function spelled_out(preedit, at_end)
  local tokens = {}
  for t in preedit:gmatch("[^%s']+") do tokens[#tokens + 1] = t end
  local full_after = false
  for i = #tokens, 1, -1 do
    local abbreviated = not tokens[i]:find("[aeiouv]")
    if abbreviated and (full_after or not at_end) then return false end
    if not abbreviated then full_after = true end
  end
  return true
end

-- ln(weight / 1e8) of the commonest reading in rime-ice's 8105 table, for the characters charged when typed with
-- a lesser reading (see "Lesser readings" in M.init): those seen to take a common character's place and never
-- seen to lose a place of their own to the charge (的, 了, 重, 传, 卡, 椎 and 区 did and are left out). The
-- charge falls on a single character only: the common uses of a lesser reading are words of the dictionary,
-- and setup_user.sh adds those rime-ice lacks (lesser-reading-words.tsv: 和好, 和匀 and the like, read huo).
local LESSER_READING = {
  ["解"] = -4.3336, ["都"] = -5.0604, ["给"] = -3.5270, ["没"] = -2.5822, ["会"] = -2.6846,
  ["还"] = -2.6918, ["着"] = -4.1249, ["觉"] = -3.7412, ["大"] = -2.2229, ["约"] = -5.2472,
  ["露"] = -5.1044, ["阿"] = -4.7476, ["娜"] = -5.8553, ["扎"] = -6.1930, ["和"] = -2.7723,
  ["色"] = -3.9178, ["落"] = -4.5523,
}

-- A word's weight in a sentence before lambda: the dictionary's less the word penalty and the charge of a lesser
-- reading.
local function word_weight(env, text, ph)
  local w = (ph and ph.weight or 0) - env.word_penalty
  if ph and env.reading_share then
    local best = LESSER_READING[text]
    if best and ph.weight < best - 0.01 then w = w + env.reading_share / env.lambda * (ph.weight - best) end
  end
  return w
end

-- The words of query `q` at key `s` as the engine gives them, user words with the dictionary's weight as floor.
-- The user's own words (own_words) of two or more characters in a list of the lattice: user words, which the LM
-- floor lets through (see own_words in M.init).
local function mark_own(env, list)
  for _, ed in ipairs(list) do
    if #ed.ids >= 2 and env.own[ed.text] then ed.user = true end
  end
end

-- The sentence's preedit, shown while it is highlighted: its words' syllables as the engine segmented them
-- ("mei zuo dao"), as a word of the engine shows its own. A word the engine did not list (one of the user's
-- own words found apart from it) shows its keys as typed.
local function sentence_preedit(env, input, best)
  local parts, h = {}, best
  while h.ed do
    local s = h.parent.e or 0
    parts[#parts + 1] = h.ed.pre or input:sub(s + 1, h.e)
    h = h.parent
  end
  for i = 1, math.floor(#parts / 2) do parts[i], parts[#parts + 1 - i] = parts[#parts + 1 - i], parts[i] end
  local p = table.concat(parts, " ")
  return env.preedit_format and env.preedit_format:apply(p, true) or p
end

local function engine_words(env, input, s, q, cut, sg)
  local m = env.model
  local n, user = 0, false
  local list = {}
  for c in candidates(env.words, q, sg) do
    if c.type ~= "sentence" and not (cut and c.type == "completion") and not overlong(c) then
      n = n + 1
      if n > env.max_words then break end
      local e = s + (c._end - c.start)
      if spelled_out(c.preedit, e == #input) then
        local ph = c:get_genuine():to_phrase()
        -- a word of the user's own keeps its weight: the user typed that reading
        local w = c.type == "user_phrase" and (ph and ph.weight or 0) - env.word_penalty
          or word_weight(env, T(c.text), ph)
        list[#list + 1] = { e = e, text = T(c.text), w = w, pre = c.preedit,
          ids = m:encode(T(c.text)), user = c.type == "user_phrase" or nil,
          full_end = e == #input and (c.preedit:match("[^%s']+$") or ""):find("[aeiouv]") ~= nil }
        user = user or c.type == "user_phrase"
      end
    end
  end
  local top, known = {}, {} -- per end, the highest weight of a word over the same keys; dictionary words
  for _, ed in ipairs(list) do
    if not top[ed.e] or ed.w > top[ed.e] then top[ed.e] = ed.w end
  end
  if user and env.plain then
    local k = 0
    for c in candidates(env.plain, q, sg) do
      k = k + 1
      if k > env.max_words then break end
      local ph = c.type ~= "sentence" and c:get_genuine():to_phrase()
      if ph then known[(c._end - c.start) .. T(c.text)] = word_weight(env, T(c.text), ph) end
    end
  end
  for _, ed in ipairs(list) do
    if ed.user then
      local w = known[(ed.e - s) .. ed.text]
      if w and w > ed.w then ed.w = w end
      if #ed.ids < 2 then ed.user = nil
      else
        if env.user_bonus then ed.w = math.max(ed.w, top[ed.e] + env.user_bonus) end
        -- the LM floor: only for a word the dictionary lacks (with env.plain unset, every user word)
        if w then ed.user = nil end
      end
    end
  end
  if env.own then mark_own(env, list) end
  return list, n
end

-- The words of query `q` at key `s` from the translator without the user dictionary,
-- and how the engine cut the keys into syllables: list.steps[offset][token] for every syllable
-- of every candidate, as typed (its preedit). What syllables a token stands for is learned from the candidates'
-- own codes (syl_of[token]); once a list read to its end has shown a token alone, all of them are known. Most
-- lists stop at max_words, so a candidate's code is decoded only the first time it is seen (its text with its
-- preedit; decoding every one took 240 decodes a keystroke). At most 2000 are remembered: with 20000, the garbage
-- collector's passes over them cost 3.5 ms a keystroke in a clean user directory, more than the decodes saved.
-- list.loose: the query has abbreviated syllables. The engine keeps them only in a query that ends in one, and
-- with them come cuts that a query ending in a whole syllable does not have (zhon g for zhong). The engine's
-- sentence is read for its cut too, never as a word: under 小鹤双拼 a half-typed last syllable (yehvqih, h for hx)
-- may be in it alone, the dictionary having no word over all of the keys and no abbreviation in the middle.
local function plain_words(env, input, s, q, cut, sg)
  local m, list, n, steps, alone, loose = env.model, {}, 0, {}, {}, false
  local syl_of, done = env.syl_of, env.syl_done
  for c in candidates(env.plain, q, sg) do
    local sentence = c.type == "sentence"
    if sentence or not (cut and c.type == "completion" or overlong(c)) then
      if not sentence then
        n = n + 1
        if n > env.max_words then break end
      end
      local e = s + (c._end - c.start)
      local ph = c:get_genuine():to_phrase()
      local preedit = c.preedit -- each read of a candidate's field goes through librime-lua: read once
      -- The same candidates come back at every keystroke, so what depends only on the preedit (its tokens, whether
      -- its keys are spelled out) and the text's ids are remembered, up to WORD_MEMO in all before starting again.
      local pi = env.preedit_memo[preedit]
      if not pi then
        local toks, total = {}, 0
        for t in preedit:gmatch("[^%s']+") do
          toks[#toks + 1] = t
          total = total + #t
        end
        pi = { toks = toks, total = total }
        env.memo_n = env.memo_n + 1
        if env.memo_n > WORD_MEMO then env.preedit_memo, env.ids_memo, env.memo_n = {}, {}, 0 end
        env.preedit_memo[preedit] = pi
      end
      local toks, total, learn = pi.toks, pi.total, false
      for i = 1, #toks do
        if not done[toks[i]] then learn = true; break end
      end
      if total == e - s then
        local off = 0
        for _, t in ipairs(toks) do
          local at = steps[off]
          if not at then at = {}; steps[off] = at end
          at[t] = true
          off = off + #t
          if not loose and not spelled(env, t) then loose = true end
        end
        if #toks == 1 and not sentence then alone[toks[1]] = true end
        local was = learn and ph and env.learned[preedit]
        if learn and ph and not (was and was[c.text]) then
          if not was then was = {}; env.learned[preedit] = was end
          was[c.text] = true
          env.learned_n = env.learned_n + 1
          if env.learned_n > 2000 then env.learned, env.learned_n = {}, 0 end
          local syls = env.mem:decode(ph.code)
          if #syls == #toks then
            for i, t in ipairs(toks) do
              local known = syl_of[t]
              if not known then known = {}; syl_of[t] = known end
              local syl, seen = syls[i], false
              for _, x in ipairs(known) do if x == syl then seen = true; break end end
              if not seen then known[#known + 1] = syl end
            end
          end
        end
      end
      local at_end, out = e == #input, false
      if not sentence then
        if at_end then out = pi.out_end else out = pi.out_mid end
        if out == nil then
          out = spelled_out_keys(env, preedit, at_end)
          if at_end then pi.out_end = out else pi.out_mid = out end
        end
      end
      if out then
        local text = T(c.text)
        local ids = env.ids_memo[text]
        if not ids then
          ids = m:encode(text)
          env.ids_memo[text], env.memo_n = ids, env.memo_n + 1
        end
        local full_end = false
        if at_end then
          full_end = pi.last_spelled
          if full_end == nil then
            full_end = spelled(env, preedit:match("[^%s']+$") or "")
            pi.last_spelled = full_end
          end
        end
        list[#list + 1] = { e = e, text = text, w = word_weight(env, text, ph), ids = ids,
          full_end = full_end, pre = preedit }
      end
    end
  end
  if n <= env.max_words then
    for t in pairs(alone) do done[t] = true end
  end
  if env.own then mark_own(env, list) end
  list.steps, list.loose = steps, loose
  if n > env.max_words then -- cut at max_words: the longest words are in it, down to this end
    local low = #input
    for _, ed in ipairs(list) do if ed.e < low then low = ed.e end end
    list.low = low
  end
  return list
end

-- The user's words typed from key `s` on, within `limit` keys of the input, along the syllables the
-- engine cut the keys into: own[offset][token], this position's query, and shared[pos][token], the other
-- positions' queries of the same kind (past the end of this position's query only those).
-- found[i] = {e, text, weight, full_end, short, spelling}, loose[i] the same for words
-- whose last syllables are abbreviated (short: how many): only in a query with abbreviations and only where the
-- word reaches the end of the input, as spelled_out asks. A syllable is abbreviated when typed without a vowel, or
-- as its first letter only (a for ao; the engine's a alone is 啊). Two letters with a vowel are a spelling of
-- their own (rime-ice: to for tou and tong), whole like any other. Since a word that takes an abbreviated syllable
-- has to go on in abbreviated ones to the end, such a syllable is looked up only where tail[] says the end can be
-- reached so (without it a keystroke looked up as many as 6400 keys, 56 ms at the 99th percentile).
local function user_matches(env, input, s, limit, own, shared, abbreviations, found, loose, tail)
  local N = #input
  local syl_of = env.syl_of
  local visit
  local function step(pos, code, run, t)
    local nxt = pos + #t
    local syls = syl_of[t]
    if not syls or nxt > limit then return end
    local plain = spelled(env, t)
    for _, syl in ipairs(syls) do
      local short = not plain or (#t == 1 and t ~= syl and syl:sub(1, 1) == t)
      if (short and abbreviations and tail[nxt]) or (not short and run == 0) then
        local r = run + (short and 1 or 0)
        local key = code .. syl .. " "
        local words, deeper = user_entry(env, key)
        if words and (r == 0 or nxt == N) then
          local into, full = r > 0 and loose or found, nxt == N and not short
          for text, w in words:gmatch("([^\t]+)\t([^\t]+)") do
            into[#into + 1] = { nxt, text, tonumber(w), full, r, key }
          end
        end
        if deeper and nxt < limit then visit(nxt, key, r) end
      end
    end
  end
  visit = function(pos, code, run)
    local mine, theirs = own[pos - s], shared[pos]
    if mine then
      for t in pairs(mine) do step(pos, code, run, t) end
    end
    if theirs and theirs ~= mine then
      for t in pairs(theirs) do
        if not (mine and mine[t]) then step(pos, code, run, t) end
      end
    end
  end
  visit(s, "", 0)
end

local SHORT = math.log(0.5) -- what the engine takes off a word's weight for each abbreviated syllable

local function heavier(a, b) return a[3] + a[5] * SHORT > b[3] + b[5] * SHORT end

-- The user's words added to the lattice of the dictionary's words. A word the dictionary has keeps
-- the higher of the two weights; another is a user word. Of the loose ones a position takes the user_loose
-- heaviest. A word is looked up to the end of the input, not only within the position's query: the engine learns
-- a sentence the user corrected as one word, usually longer than lattice_lookahead's 20 keys, and the queries'
-- limit would hide it (one correction of each wrong dev sentence: right again 51.5 / 52.3%, web / chat, against
-- 83.0 / 82.8% so). Without user words nothing changes: the walk ends at the first syllable.
local function add_user_words(env, input, edges, lists, steps, clean)
  local m, penalty, bonus = env.model, env.word_penalty, env.user_bonus
  local N = #input
  local tail = { [N] = true } -- the keys from here to the end can be typed as abbreviated syllables only
  for pos = N - 1, 0, -1 do
    local toks = steps[pos]
    if toks then
      for t in pairs(toks) do
        if tail[pos + #t] and (#t == 1 or not spelled(env, t)) then tail[pos] = true; break end
      end
    end
  end
  for s, words in pairs(edges) do
    local found, loose = {}, {}
    local list = lists[s]
    user_matches(env, input, s, N, list.steps, list.loose and steps or clean, list.loose, found, loose, tail)
    if #loose > env.user_loose then
      table.sort(loose, heavier)
      for i = env.user_loose + 1, #loose do loose[i] = nil end
    end
    for _, x in ipairs(loose) do found[#found + 1] = x end
    if #found > 0 then
      local have, top = {}, {}
      for i, ed in ipairs(words) do
        have[ed.e .. "\0" .. ed.text] = i
        if not top[ed.e] or ed.w > top[ed.e] then top[ed.e] = ed.w end
      end
      local low = list.low or 0 -- where the engine's list was cut, shorter words are left out as there
      for _, x in ipairs(found) do
        local e, text = x[1], x[2]
        if e < low then goto skip end
        local w = x[3] + x[5] * SHORT - penalty
        local i = have[e .. "\0" .. text]
        local ed = i and words[i]
        if ed then
          w = math.max(w, ed.w)
          if bonus and #ed.ids >= 2 then w = math.max(w, (top[e] or w) + bonus) end
          if w ~= ed.w then
            words[i] = { e = e, text = text, w = w, ids = ed.ids, user = ed.user, full_end = ed.full_end,
              pre = ed.pre }
          end
        else
          local ids = m:encode(text)
          if #ids > 0 then
            if bonus and #ids >= 2 then w = math.max(w, (top[e] or w) + bonus) end
            words[#words + 1] = { e = e, text = text, w = w, ids = ids, user = #ids >= 2 or nil, full_end = x[4],
              code = x[6] }
            have[e .. "\0" .. text] = #words
          end
        end
        ::skip::
      end
    end
  end
end

-- The word lattice: edges[s] = list of {e, text, w, ids} for the words spanning keys s+1..e, from the
-- schema's own translator queried at every reachable position (at most `max_words` words each).
-- With `lattice_lookahead` K > 0 a query sees at most K keys. This is not exact: librime prunes a query's
-- whole syllable graph by the kind of spelling its input ends with, so a shorter query can give other
-- words even far from its end. Words completed past a shortened query's end are left out. A shortened
-- query's words are kept while the input only grows, since the next keystrokes give the same query.
-- K 20 with the query ended at a syllable boundary (`lattice_lookahead_trim`) against K 64, on the dev sets in real Rime:
-- web 77.7 / 77.8, chat 84.7 / 84.7, long inputs right 20.23 / 19.89 % (CER 6.55 / 6.61); per-key p99 with a
-- long-time user's dictionary 119 / 279 ms, without one 61 / 92 ms. K 16 untrimmed lost chat 0:13.
local function lattice(env, input, seg)
  local K = env.lookahead
  if env.user_dirty then
    -- A Memory's user dictionary reads the count of commits (its tick) once, when it is made, and the engine's own
    -- one counts on alone: left as it is, this one would never see the words of this session grow old (a word
    -- just committed weighs about e^6 more, fading over some 200 commits). A new one reads the count again. Made
    -- only where the old ones can be let go (settle); kept until then, a few at most.
    if env.mem0.disconnect then
      local ok, mem = pcall(Memory, env.engine, env.engine.schema)
      if ok and mem then
        if env.mem ~= env.mem0 then table.insert(env.stale, env.mem) end
        if #env.stale >= 16 then settle(env) end
        env.mem = mem
      end
    end
    env.ucache, env.udeep, env.ucount, env.user_dirty = {}, {}, 0, nil
  end
  local old = env.lattice_input
  local cache = K > 0 and old and #input >= #old and input:sub(1, #old) == old and env.lattice_cache or {}
  local kept = {}
  local edges, todo, seen = {}, { 0 }, { [0] = true }
  local lists = {}
  -- the syllables at each key: of every query, of those without abbreviations
  local steps, clean, mine, mine_clean = {}, {}, {}, {}
  local function merge(into, copied, s, from) -- (a list's own tables are shared with the cache: copied before a change)
    for off, toks in pairs(from) do
      local at = into[s + off]
      if not at then into[s + off] = toks
      elseif at ~= toks then
        if not copied[s + off] then
          local copy = {}
          for t in pairs(at) do copy[t] = true end
          at, into[s + off], copied[s + off] = copy, copy, true
        end
        for t in pairs(toks) do at[t] = true end
      end
    end
  end
  local m = env.model
  while #todo > 0 do
    local s = table.remove(todo)
    if s < #input then
      local q = input:sub(s + 1)
      local cut = K > 0 and #q > K
      if cut then
        q = q:sub(1, K)
        -- a query that ends inside a syllable makes librime prune the whole syllable graph as for a spelling
        -- still being typed (and change the words far from its end): end it after the last vowel, n or g
        if env.lookahead_trim then q = q:gsub("[^aeiouvng]+$", "") end
      end
      local key = cut and s .. "\t" .. q
      local list = key and cache[key]
      if not list then
        local sg = Segment(s, s + #q)
        sg.tags = seg.tags
        if env.mem then list = plain_words(env, input, s, q, cut, sg)
        else list = engine_words(env, input, s, q, cut, sg) end
      end
      if key then kept[key] = list end
      local words = {}
      for _, ed in ipairs(list) do
        if not seen[ed.e] then seen[ed.e] = true; todo[#todo + 1] = ed.e end
        if #ed.ids > 0 then words[#words + 1] = ed end
      end
      edges[s] = words
      if list.steps then
        lists[s] = list
        merge(steps, mine, s, list.steps)
        if not list.loose then merge(clean, mine_clean, s, list.steps) end
      end
    end
  end
  env.lattice_input, env.lattice_cache = input, kept
  if env.mem then
    add_user_words(env, input, edges, lists, steps, clean)
  end
  local bare = true -- no word reaches the end with a syllable spelled out: the input ends in a bare initial
  for _, words in pairs(edges) do
    for _, ed in ipairs(words) do
      if ed.full_end then bare = false; break end
    end
    if not bare then break end
  end
  return edges, bare
end

local function by_score(a, b) return a.total > b.total end

-- Whether `text`, a hypothesis whose last word took `added` bytes, holds a banned phrase that ends in that word.
local function has_banned(env, text, added)
  local banned = env.banned
  if not banned then return false end
  local tail = text:sub(-(added + env.banned_bytes))
  for i = 1, #banned do
    if tail:find(banned[i], 1, true) then return true end
  end
  return false
end

-- Beam search over the lattice from key position `from`, where the hypothesis `start` ends; B hypotheses
-- kept per position, K extensions per end position scored in full. Each hypothesis links to the one it
-- extends (parent), with the word that extended it (ed) and where it ends (e). Returns the best complete hypothesis
-- (nil when none) and the beams by end position.
-- With `rest` (end position -> estimated best continuation from there), hypotheses reaching a position
-- that has one are not extended but estimated: the best such estimate is the third value returned.
local function search(env, input, edges, from, start, B, K, rest)
  local lambda, floor = env.lambda, env.user_lm_floor
  local beams = { [from] = { start } }
  local estimate
  for p = from, #input - 1 do
    local beam, words = beams[p], edges[p]
    if beam and rest and p > from and rest[p] then
      table.sort(beam, by_score)
      local v = beam[1].total + rest[p]
      if not estimate or v > estimate then estimate = v end
    elseif beam and words then
      table.sort(beam, by_score)
      local by_end = {}
      local plan = new_plan(env) -- the hypotheses' states, two at a time
      for h = 1, plan and math.min(#beam, B) or 0 do
        local hyp = beam[h]
        if not plan_state(env, plan, hyp.text, hyp.ids, hyp.n) then break end
      end
      run_plan(env, plan)
      -- what of each word's estimate does not depend on the hypothesis, worked out once per list of words (the
      -- lattice's lists do not change once it is built); the sum keeps its order, so the estimates are unchanged
      local first_id, dict_part, later_part = words.first_id, words.dict_part, words.later_part
      if not first_id then
        first_id, dict_part, later_part = {}, {}, {}
        for i, ed in ipairs(words) do
          first_id[i], dict_part[i], later_part[i] = ed.ids[1], lambda * ed.w, (#ed.ids - 1) * INTERNAL
        end
        words.first_id, words.dict_part, words.later_part = first_id, dict_part, later_part
      end
      -- With the C kernel the loop over the words runs there (State:pick): it returns the continuations that
      -- enter a list, in order, and only those are put into the lists here.
      local pack, picker, picked = words.pack, nil, nil
      if charmodel.pack and K > 0 then
        if not pack then
          local ends, user = {}, {}
          for i, ed in ipairs(words) do ends[i], user[i] = ed.e, ed.user and true or false end
          pack = charmodel.pack(first_id, dict_part, later_part, ends, user)
          words.pack = pack
        end
        picker, picked = charmodel.picker(K, #input + 1), env.picked
        if not picked then picked = {}; env.picked = picked end
      end
      for h = 1, math.min(#beam, B) do
        local hyp = beam[h]
        -- out of model steps, characters are scored as if right after the context
        local node = state_of(env, hyp.text, hyp.ids, hyp.n) or env.root.state
        local score, total = node.score, hyp.total
        if picker then
          local got = node:pick(picker, pack, total, floor, picked)
          for g = 0, got - 1 do
            local ed, pre, first = words[picked[3 * g + 1]], picked[3 * g + 2], picked[3 * g + 3]
            local list = by_end[ed.e]
            if not list then list = {}; by_end[ed.e] = list end
            local n = #list
            if n == K then n = n - 1 end
            while n > 0 and list[n].pre < pre do
              list[n + 1] = list[n]
              n = n - 1
            end
            list[n + 1] = { pre = pre, hyp = hyp, ed = ed, first = first }
          end
        else
          for i = 1, #words do
            local ed = words[i]
            local first = score(node, first_id[i])
            if ed.user and floor and first < floor then first = floor end
            -- only the K best per end position go on, so each list keeps those K alone, best first
            local pre = total + first + dict_part[i] + later_part[i]
            local list = by_end[ed.e]
            if not list then list = {}; by_end[ed.e] = list end
            local n = #list
            if K > 0 and (n < K or pre > list[n].pre) then
              if n == K then n = n - 1 end
              while n > 0 and list[n].pre < pre do
                list[n + 1] = list[n]
                n = n - 1
              end
              list[n + 1] = { pre = pre, hyp = hyp, ed = ed, first = first }
            end
          end
        end
      end
      plan = new_plan(env) -- the states of the words' later characters, two at a time
      local ends, going = {}, plan ~= nil
      for e, cand in pairs(by_end) do
        ends[#ends + 1] = e
        for k = 1, going and math.min(#cand, K) or 0 do
          local hyp, ed = cand[k].hyp, cand[k].ed
          local ids, text, n = { unpack(hyp.ids) }, hyp.text, hyp.n
          for j = 1, #ed.ids - 1 do
            ids[n + 1] = ed.ids[j]
            n = n + 1
            text = text .. utf8.char(utf8.codepoint(ed.text, (utf8.offset(ed.text, j))))
            if going then going = plan_state(env, plan, text, ids, n) end
          end
        end
      end
      run_plan(env, plan)
      for _, e in ipairs(ends) do
        local cand = by_end[e]
        local list = beams[e]
        if not list then list = {}; beams[e] = list end
        for k = 1, math.min(#cand, K) do
          local c = cand[k]
          local hyp, ed = c.hyp, c.ed
          local ids = { unpack(hyp.ids) }
          local lm, text, n = hyp.lm + c.first, hyp.text, hyp.n
          for j = 1, #ed.ids do
            if j > 1 then
              local sc = (state_of(env, text, ids, n) or env.root.state):score(ed.ids[j])
              lm = lm + ((ed.user and floor and sc < floor) and floor or sc)
            end
            ids[n + 1] = ed.ids[j]
            n = n + 1
            text = text .. utf8.char(utf8.codepoint(ed.text, (utf8.offset(ed.text, j))))
          end
          local dict = hyp.dict + ed.w
          if has_banned(env, text, #ed.text) then
            if e == #input then env.banned_whole = true end
          else
            list[#list + 1] = { lm = lm, dict = dict, total = lm + lambda * dict, text = text, n = n, ids = ids,
              parent = hyp, ed = ed, e = e }
          end
        end
      end
    end
  end
  local final = beams[#input]
  if not final or #final == 0 then return nil, beams, estimate end
  table.sort(final, by_score)
  return final[1], beams, estimate
end

function M.decode(env, input, edges)
  return search(env, input, edges, 0, { lm = 0.0, dict = 0.0, total = 0.0, text = "", n = 0, ids = {} }, env.beam,
    env.expand)
end

local function write_log(env, input, text, ms, lattice_ms, bg, extra)
  if env.log then
    env.log:write(string.format("%s\t%s\t%.1f\t%d\t%.1f\t%s\t%d%s\n", input, text or "", ms, env.computed,
      lattice_ms, env.root.text, bg, extra or ""))
    env.log:flush()
  end
  if env.timing then
    env.timing:write(string.format("%d\t%.1f\t%d\t%.1f\t%d%s\n", #input, ms, env.computed, lattice_ms, bg,
      extra or ""))
    env.timing:flush()
  end
end

-- English words: with `english` (a translator of English words, in rime_ice table_translator@melt_eng), an input
-- that spells one English word whole gets that word first and the sentence second where the engine alone would
-- show the word first: its candidate for the word outranks the first candidate of the schema's own translator
-- (it spans more of the input, or has the higher quality). Without this the sentence always went first, also where
-- the keys only happen to cut into syllables (retire: 热体热 before retire; so for all 4538 words of rime-ice's
-- English dictionaries that rime-ice alone shows first and that cut into syllables). Where the
-- engine prefers its Chinese word (women: 我们, long: 龙), the sentence stays first. Where the search dropped a
-- sentence over the whole input for a banned phrase, the word is followed by no sentence of ours (the next best
-- would be as made up: 热体热 banned, 热提热). Returns the word, or nil.
local function english_word(env, input, seg)
  if not env.english then return nil end
  local word
  for c in candidates(env.english, input, seg) do
    if c._end - c.start < #input then break end
    if c.text:lower() == input then word = c; break end
  end
  if not word then return nil end
  for c in candidates(env.words, input, seg) do
    if c._end >= word._end and c.quality >= word.quality then return nil end
    break
  end
  return word.text
end

function M.func(input, seg, env)
  M.current, M.scored = nil, nil
  env.shown = nil
  if env.broken and seg:has_tag("abc") then -- the model did not load (M.init): the message, and nothing else
    M.current = { broken = true, input = input, start = seg.start, _end = seg._end }
    yield(Candidate("pinyinlm_error", seg.start, seg._end, env.broken, ""))
    return
  end
  if not env.model or not seg:has_tag("abc") then return end
  local short = #input < env.min_keys -- no sentence; with the ranking filter the search still runs for it
  if short and not env.rank then return end
  local t0 = os.clock()
  env.input, env.steps, env.computed = input, 0, 0
  if env.cleared and env.isolate then env.root, env.shadow = nil, nil end -- (evaluation; window reads env.root)
  local context = window(env, history(env) .. picked_before(env, seg))
  if not env.root or context ~= env.root.text or env.memo_size > MEMO_LIMIT then reset_memo(env, context)
  elseif env.cleared then env.memo, env.memo_size = { [""] = env.root.state }, 1 end
  env.cleared = nil
  if not env.carry_over then env.memo, env.memo_size = { [""] = env.root.state }, 1 end -- (ablation)
  local edges, bare = lattice(env, input, seg)
  -- Bare initials: a keystroke that ends the input in a bare initial ("...yanj") makes the last character
  -- any of dozens of syllables' characters, most of which the next letter rules out; with bare_steps its
  -- search and background steps stop sooner, and the steps go to the keystrokes after it.
  env.bare = bare and env.bare_steps ~= nil
  -- Long inputs: past long_keys keys the lattice, the search over the whole input and the word ranking take more
  -- of a keystroke than its model steps, so a keystroke there runs at most long_steps steps and no ranking (the
  -- menu after the sentence keeps the engine's order); the states it leaves are taken up by the next keystrokes.
  local long = env.long_keys > 0 and #input > env.long_keys
  if env.bare then env.limit = env.steps + env.bare_steps
  elseif long then env.limit = env.steps + env.long_steps
  else env.limit = env.max_steps > 0 and env.steps + env.max_steps or math.huge end
  local t1 = os.clock()
  env.banned_whole = nil -- whether the search dropped a sentence over the whole input for a banned phrase
  local best, beams = M.decode(env, input, edges)
  local text = not short and best and best.text or nil
  local word = text and english_word(env, input, seg)
  -- after an English word, a sentence that only came up because a banned one was dropped is not shown
  if word and env.banned_whole then text = nil end
  if env.learn and text then -- the sentence's words, for learning a correction that ends with it
    local words, h = {}, best
    while h.ed do
      table.insert(words, 1, { h.parent.e or 0, h.e, h.ed.text, h.ed.code })
      h = h.parent
    end
    env.shown = { start = seg.start, input = input, text = text, words = words, tags = seg.tags }
  end
  if env.rank and not long then -- the ranking filter goes on from here, then runs the background steps
    M.current = { env = env, input = input, start = seg.start, _end = seg._end, edges = edges, beams = beams,
      best = best, text = text, ms = (os.clock() - t0) * 1000, lattice_ms = (t1 - t0) * 1000 }
  else
    local bg = background(env, best)
    if env.log or env.timing then write_log(env, input, text, (os.clock() - t0) * 1000, (t1 - t0) * 1000, bg) end
  end
  if M.current then M.current.english = word end
  if text then
    local weight, nwords, h = 0.0, 0, best -- the sentence's words: their dictionary weights, as the search took them
    while h.ed do
      weight, nwords, h = weight + h.ed.w + env.word_penalty, nwords + 1, h.parent
    end
    M.scored = { env = env, input = input, start = seg.start, _end = seg._end, text = text, weight = weight,
      nwords = nwords }
  end
  if word then
    local c = Candidate("english", seg.start, seg._end, word, "")
    c.quality = 1001
    yield(c)
  end
  if text then
    local c = Candidate("sentence", seg.start, seg._end, text, "")
    c.quality = 1000
    c.preedit = sentence_preedit(env, input, best)
    yield(c)
  end
end

-- Word ranking ----------------------------------------------------------------------------------------
-- lua_filter@*sentence_maker*rank, after the uniquifier. Of the first `rank_pool` candidates of the menu
-- (after the sentence, which stays first) the `rank_top` best (rank_top - 1 after a sentence) go first, the
-- rest keep the engine's order. A word's score is that of the best sentence it starts, the same score the
-- sentence search uses: the word's LM score after the context + lambda * (dictionary weight - word_penalty),
-- plus the best continuation over the rest of the input:
--   * none when the word spans the input;
--   * when the search kept the word as a first word: below it, the best complete sentence; else the best
--     estimate of what it led to, down to the hypotheses nothing was kept below, which count their own
--     score plus the best continuation found from where they end (as the beam compared them there);
--   * else a beam-1 search on from the word, up to the positions with such a best continuation.
-- Characters of a word after the first whose state is not memoized get INTERNAL; with rank_steps, up to
-- that many of the model steps the keystroke has left (of max_steps, shared with the sentence search)
-- compute them for the words at the top, best first, and later keystrokes go on from the memo. (The
-- search's own steps over the keystrokes already compute most of them: on dev 4 steps gained 0-0.6
-- points and cost 7 ms per keystroke, so the default is 0.) Candidates that are not words of the lattice
-- (other translators, abbreviations inside the input) keep their places; the engine's own sentence is
-- dropped when ours is shown. Emoji (what a simplifier such as rime-ice's simplifier@emoji puts after a word:
-- a conversion of the word with no Chinese character in it) are taken out of the pool and put at menu position
-- emoji_at, or from emoji_at - 1 on when there are two or more, whatever the page size: ranked away from the
-- word they came from, they would otherwise stay in its old place.

local function prefixes(text) -- prefixes[j] = the first j characters
  local p, j = {}, 0
  for pos in utf8.codes(text) do
    if j > 0 then p[j] = text:sub(1, pos - 1) end
    j = j + 1
  end
  if j > 0 then p[j] = text end
  return p
end

-- The word's LM score after the context from memoized states, and whether all of them were there.
local function word_lm(env, it)
  local st, lm, exact, ids, floor = env.memo[""], 0.0, true, it.ed.ids, env.user_lm_floor
  for j = 1, #ids do
    if st then
      local sc = st:score(ids[j])
      lm = lm + ((it.ed.user and floor and sc < floor) and floor or sc)
    else lm, exact = lm + INTERNAL, false end
    st = memo_node(env, it.pre[j], j)
  end
  return lm, exact
end

local function by_rank(a, b) return a.score > b.score end

-- Scores the words among items (it.ed set) and returns them best first.
local function rank_words(cur, items, top)
  local env, input, beams = cur.env, cur.input, cur.beams
  local root = beams[0] and beams[0][1]
  for _, h in ipairs(beams[#input] or {}) do -- best complete score below each hypothesis
    local x = h
    while x and not (x.best and x.best >= h.total) do
      x.best = h.total
      x = x.parent
    end
  end
  -- the hypotheses each one led to, their end positions, and per end position the best continuation
  -- found from there (the best complete score below a hypothesis ending there minus its own score)
  local children, at, rep = {}, {}, {}
  for p, list in pairs(beams) do
    for _, x in ipairs(list) do
      at[x] = p
      if x.parent then
        local c = children[x.parent]
        if not c then c = {}; children[x.parent] = c end
        c[#c + 1] = x
      end
      if x.best and (not rep[p] or x.best - x.total > rep[p]) then rep[p] = x.best - x.total end
    end
  end
  -- Estimated best complete score below hypothesis x: from a complete sentence below it, else the best
  -- of its children's, else (nothing below it was kept) its own score plus the best continuation from
  -- its end position, as the beam compared it there; nil when there is none.
  local estimates = {}
  local function estimate(x)
    local v = estimates[x]
    if v ~= nil then return v or nil end
    v = x.best
    if not v then
      for _, k in ipairs(children[x] or {}) do
        local ek = estimate(k)
        if ek and (not v or ek > v) then v = ek end
      end
      if not v and rep[at[x]] then v = x.total + rep[at[x]] end
    end
    estimates[x] = v or false
    return v
  end
  local own = {} -- the search's hypothesis of each first word
  for _, list in pairs(beams) do
    for _, x in ipairs(list) do
      if x.parent == root then own[x.text .. "\t" .. at[x]] = x end
    end
  end
  local words, first = {}, {}
  for _, it in ipairs(items) do
    if it.ed then
      words[#words + 1] = it
      first[#words] = it.ed.ids[1]
      it.pre = prefixes(T(it.c.text))
    end
  end
  if #words == 0 then return words end
  env.memo[""]:scores(first)
  for _, it in ipairs(words) do
    local lm, exact = word_lm(env, it)
    it.a, it.exact = lm + env.lambda * it.ed.w, exact
    local e = it.ed.e
    if e == #input then
      it.suffix = 0.0
    else
      local x = own[T(it.c.text) .. "\t" .. e]
      local v = x and estimate(x)
      if v then
        it.suffix = v - x.total
      else -- the search did not keep the word, or nothing it led to: a beam-1 search on from it, up to
        -- where the search found continuations
        local ids = it.ed.ids
        local best, _, v = search(env, input, cur.edges, e,
          { lm = 0.0, dict = 0.0, total = 0.0, text = T(it.c.text), n = #ids, ids = ids }, 1, 1, rep)
        if best and (not v or best.total > v) then v = best.total end
        it.suffix = v or -1e9
      end
    end
    it.score = it.a + it.suffix
  end
  table.sort(words, by_rank)
  -- spare model steps: the characters of the words at the top, best first
  for _ = 1, #words do
    if env.steps >= env.limit then break end
    local it
    for i = 1, math.min(top, #words) do
      if not words[i].exact then it = words[i]; break end
    end
    if not it then break end
    local ids = it.ed.ids -- (inexact words have at least two characters)
    state_of(env, it.pre[#ids - 1], ids, #ids - 1)
    local lm, exact = word_lm(env, it)
    it.a, it.exact = lm + env.lambda * it.ed.w, exact
    it.score = it.a + it.suffix
    table.sort(words, by_rank)
  end
  return words
end

-- An emoji candidate: a conversion of a candidate (OpenCC through a simplifier) with no Han character in it.
local function is_emoji(c)
  if c.type == "sentence" or c:get_genuine().text == c.text then return false end
  for _, cp in utf8.codes(c.text) do
    if (cp >= 0x3400 and cp <= 0x9FFF) or (cp >= 0x20000 and cp <= 0x3FFFF) or (cp >= 0xF900 and cp <= 0xFAFF) then
      return false
    end
  end
  return true
end

local function rank_order(cur, buf, top)
  local index = {}
  for _, ed in ipairs(cur.edges[0] or {}) do
    local key = ed.text .. "\t" .. ed.e
    if not index[key] then index[key] = ed end
  end
  local items = {}
  for i, c in ipairs(buf) do
    items[i] = { c = c, ed = c.type ~= "sentence" and index[T(c.text) .. "\t" .. (c._end - cur.start)] or nil }
  end
  local words = rank_words(cur, items, top)
  local out, used, k = {}, {}, 1
  for slot = 1, top do
    local it = items[slot]
    if it and not it.ed then -- keeps its place
      out[#out + 1], used[it] = it.c, true
    else
      while words[k] and used[words[k]] do k = k + 1 end
      if words[k] then out[#out + 1], used[words[k]] = words[k].c, true end
    end
  end
  for _, it in ipairs(items) do
    if not used[it] then out[#out + 1] = it.c end
  end
  return out
end

-- Takes the emoji out of the pool and puts them back from menu position `at` (`at` - 1 for two or more); `shown`
-- candidates are already in the menu.
local function place_emoji(buf, at, shown, rank)
  if at <= 0 then return rank(buf) end
  local words, emoji = {}, {}
  for _, c in ipairs(buf) do
    if is_emoji(c) then emoji[#emoji + 1] = c else words[#words + 1] = c end
  end
  if #emoji == 0 then return rank(buf) end
  local out = rank(words)
  local pos = math.max(1, math.min(at - (#emoji > 1 and 1 or 0) - shown, #out + 1))
  for i, c in ipairs(emoji) do table.insert(out, pos + i - 1, c) end
  return out
end

M.rank = {}

-- rime-ice's search filter (lua_filter@*search@radical_pinyin): pinyin, its key (key_binder/search, else
-- <ns>/key, else "`") and a code keep the candidates whose first character the code matches, in an order of
-- its own (single characters first under the switch search_single_char). The ranking leaves such a menu as
-- the search filter made it, as it finds the key in the input the way that filter does.
function M.rank.init(env)
  local config = env.engine.schema.config
  local ns
  local filters = config:get_list("engine/filters")
  for i = 0, (filters and filters.size or 0) - 1 do
    ns = ns or filters:get_value_at(i).value:match("^lua_filter@%*search@(.+)$")
  end
  if ns then
    env.search_key = config:get_string("key_binder/search") or config:get_string(ns .. "/key") or "`"
  end
end

-- The menu in the engine's order, without banned phrases and with each text once. The uniquifier before this filter
-- misses a candidate that repeats the one just before it: `iter` takes the next candidate from it before handing
-- over the current one, which is then not in the menu yet for the uniquifier to compare with. So past `long_keys`
-- the engine's own sentence stood second with the text of ours.
local function pass(translation)
  local seen = {}
  for c in translation:iter() do
    local text = c.text
    if not seen[text] and not M.banned[T(text)] then
      seen[text] = true
      yield(c)
    end
  end
end

function M.rank.func(translation, env)
  local cur, ctx = M.current, env.engine.context
  local seg = ctx.composition:back()
  if cur and cur.broken and seg and seg.start == cur.start and seg._end == cur._end then
    M.current = nil -- the model did not load: only the translator's message stays in the menu
    for c in translation:iter() do
      if c.type == "pinyinlm_error" then yield(c) end
    end
    return
  end
  if env.search_key then
    local at = ctx.input:find(env.search_key, 1, true)
    if at and at > 1 and at + #env.search_key <= #ctx.input then
      return pass(translation)
    end
  end
  if not cur or not seg or seg.start ~= cur.start or seg._end ~= cur._end
      or ctx.input:sub(seg.start + 1, seg._end) ~= cur.input then
    return pass(translation)
  end
  M.current = nil
  local t0 = os.clock()
  local sm = cur.env
  local top, buf, n, done, seen = sm.rank_top, {}, 0, false, {}
  local function flush() -- (the menu may stop pulling once its page is full: all work before yielding)
    local steps, limit = sm.steps, sm.limit
    sm.limit = math.min(limit, steps + sm.rank_steps)
    local order = place_emoji(buf, sm.emoji_at, sm.rank_top - top,
      function(b) return rank_order(cur, b, top) end)
    sm.limit = limit
    local rank_steps = sm.steps - steps
    local bg = background(sm, cur.best)
    if sm.log or sm.timing then
      write_log(sm, cur.input, cur.text, cur.ms + (os.clock() - t0) * 1000, cur.lattice_ms, bg,
        string.format("\t%.1f\t%d", (os.clock() - t0) * 1000, math.floor(rank_steps + 0.5)))
    end
    done = true
    for _, c in ipairs(order) do yield(c) end
  end
  -- (the uniquifier only compares with candidates already in the menu, so the others are compared here; see pass)
  for c in translation:iter() do
    n = n + 1
    if M.banned[T(c.text)] then
      -- a banned phrase
    elseif cur.text and c.type == "sentence" and c.text ~= cur.text then
      -- the engine's own sentence: not shown next to ours
    elseif done then
      if not seen[c.text] then
        seen[c.text] = true
        yield(c)
      end
    elseif seen[c.text] then
      -- a duplicate of a held candidate
    elseif n == 1 and cur.english and c.type == "english" and c.text == cur.english then
      yield(c) -- the English word put before the sentence
      seen[c.text] = true
      top = top - 1
      n = 0
    elseif n == 1 and cur.text and c.type == "sentence" and c.text == cur.text then
      yield(c) -- our sentence stays first
      seen[c.text] = true
      top = top - 1
    else
      buf[#buf + 1] = c
      seen[c.text] = true
      if #buf >= sm.rank_pool then flush() end
    end
  end
  if not done then flush() end
end


-- Scoring other text -----------------------------------------------------------------------------------
-- For another Lua component of the same schema that offers candidates of its own over the input this
-- translator has just composed (a filter after it) and wants to weigh them against the sentence with the same
-- model and the same score the search ranks sentences by. Both functions answer for the latest keystroke only,
-- and give nil when there is no sentence for it (no model, an input not in its segment, too short).
--   M.sentence() -> text, input, start, _end, weight, nwords: the sentence shown, the input and segment it was
--     composed for (so that the caller can check that they are its own), and the sum of its words' dictionary
--     weights and their number, as the search took them.
--   M.score(text, floor, steps, weight, nwords) -> score, status: the LM score of text after the same context as
--     the sentence (the sum of its characters' log P, in nats; the characters as the model reads them, through
--     sentence_maker/opencc); with weight (the sum of the dictionary weights of its nwords words), the search's
--     score instead: that LM score + lambda * (weight - nwords * word_penalty), which knows the words a
--     character model does not (alone it scores a run of characters that is no word, 脑关, only a few nats
--     below a word of the same keys, 保管). It goes on from the memoized states, which already hold what text shares with the sentence and
--     the search's other hypotheses, and computes at most `steps` new ones (default score_steps); the states it
--     computes stay memoized, so the same text at the next keystroke costs nothing more. With floor it stops
--     as soon as the score so far falls below floor, since each character only lowers it. status:
--       "done"  lm is the whole text's score;
--       "below" lm, the score of a prefix of text, is already below floor, and so is the whole text's;
--       "steps" the steps ran out first: lm is the score of a prefix, an upper bound of the whole text's.
-- Its steps count against the keystroke's own (max_steps), so the background steps that come after it (see
-- the top) take fewer, and with the ranking filter a keystroke's time grows only by what the background
-- would not have used. M.score(text, nil, nil, weight, nwords) with M.sentence()'s values gives the sentence's own
-- score, its states all memoized.

function M.sentence()
  local sc = M.scored
  if not sc or sc.env.input ~= sc.input then return nil end
  return sc.text, sc.input, sc.start, sc._end, sc.weight, sc.nwords
end

function M.score(text, floor, steps, weight, nwords)
  local sc = M.scored
  if not sc or sc.env.input ~= sc.input or type(text) ~= "string" or text == "" then return nil end
  local env = sc.env
  text = T(text)
  local ids = env.model:encode(text)
  local pre = prefixes(text)
  if #ids ~= #pre then return nil end -- (one token per character, as the search assumes)
  local limit = env.limit
  env.limit = env.steps + (steps or env.score_steps)
  local lm, status = 0.0, "done"
  if weight then lm = env.lambda * (weight - (nwords or 1) * env.word_penalty) end
  for j = 1, #ids do
    local node = state_of(env, pre[j - 1] or "", ids, j - 1)
    if not node then status = "steps"; break end
    lm = lm + node:score(ids[j])
    if floor and lm < floor and j < #ids then status = "below"; break end
  end
  env.limit = limit
  return lm, status
end

return M
