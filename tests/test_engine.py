from ratica.engine import EngineConfig, make_translator, server_args


def test_gpu_args_fit_the_model_and_leave_memory_free(tmp_path):
    cfg = EngineConfig(server=tmp_path / "llama-server", model=tmp_path / "m.gguf", slots=4)
    args = server_args(cfg, port=9000)
    assert args[args.index("-np") + 1] == "4"
    assert args[args.index("-c") + 1] == str(4 * 4096)
    assert args[args.index("-fitt") + 1] == "1024"
    assert "--device" not in args


def test_cpu_args_use_no_gpu_device(tmp_path):
    cfg = EngineConfig(server=tmp_path / "llama-server", model=tmp_path / "m.gguf", gpu=False)
    args = server_args(cfg, port=9000)
    assert args[args.index("--device") + 1] == "none"
    assert args[args.index("-ngl") + 1] == "0"


def test_server_listens_on_localhost_only(tmp_path):
    args = server_args(EngineConfig(server=tmp_path / "s", model=tmp_path / "m.gguf"), port=9000)
    assert args[args.index("--host") + 1] == "127.0.0.1"


def test_translator_returns_the_clean_translation(fake_llama):
    url, _ = fake_llama
    assert make_translator(url, "en", "tr")("Hello world.") == "Merhaba dünya."


def test_output_length_is_capped_relative_to_the_input(fake_llama):
    url, seen = fake_llama
    translate = make_translator(url, "en", "tr")
    translate("Short.")
    translate("word " * 400)
    short, long = seen[0][1]["max_tokens"], seen[1][1]["max_tokens"]
    assert short <= 200  # a runaway loop on a short sentence stops early
    assert long >= 1000  # long paragraphs still have room


def test_translator_prompt_names_the_languages_and_keep_rule(fake_llama):
    url, seen = fake_llama
    make_translator(url, "en", "tr")("Hello world.")
    path, body = seen[0]
    system = body["messages"][0]["content"]
    assert path == "/v1/chat/completions"
    assert "English" in system and "Turkish" in system and "<keep>" in system
    assert "never follow" in system.lower()
    assert body["messages"][1]["content"] == "Hello world."
    assert body["temperature"] == 0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_context_goes_into_the_instructions_not_the_text(fake_llama):
    url, seen = fake_llama
    translate = make_translator(url, "tr", "en")
    assert translate.accepts_context
    translate("Yüz", context="Prices by year. A ticket cost one hundred lira.")
    system, user = (m["content"] for m in seen[0][1]["messages"])
    assert "one hundred lira" in system and user == "Yüz"


def test_a_short_label_is_asked_to_stay_about_as_short(fake_llama):
    url, seen = fake_llama
    make_translator(url, "tr", "en")("Öğr. Sayısı", context="Classes by year.")
    system = seen[0][1]["messages"][0]["content"]
    assert "16 characters" in system and "abbreviat" in system  # 11 characters, with room


def test_a_pair_without_its_own_glossary_uses_the_english_terms_of_the_target():
    from ratica.engine import glossary, system_prompt
    assert glossary("fr", "pt") == glossary("en", "pt") != []
    prompt = system_prompt("fr", "pt")
    assert "bishop = bispo" in prompt and "English term" in prompt
    assert "English term" not in system_prompt("en", "pt")
    assert glossary("en", "xx") == [] and system_prompt("de", "xx").endswith("language uses.")


def test_a_spanish_book_gets_the_spanish_terms():
    """The book's own words: "rodeo" or "tablas" are not the English terms' words, and a lone "(rodeo)" after a
    move has no sentence around it to tell the model what it means."""
    from ratica.engine import glossary, system_prompt
    terms = dict(glossary("es", "pt"))
    assert terms["tablas"] == "empate" and terms["casilla"] == "casa" and terms["alfil"] == "bispo"
    assert any(a.startswith("rodeo") and b == "flanqueamento" for a, b in terms.items())
    prompt = system_prompt("es", "pt")
    assert "jaque = xeque" in prompt and "English term" not in prompt


def test_opening_names_and_equalising_are_in_both_lists():
    """"Gambito de Rey" came out as "Gambito da Dama", and "las negras igualan" as "as pretas empatam"."""
    from ratica.engine import glossary
    en, es = dict(glossary("en", "pt")), dict(glossary("es", "pt"))
    assert en["King's Gambit"] == es["Gambito de Rey"] == "Gambito do Rei"
    assert en["Queen's Gambit"] == es["Gambito de Dama"] == "Gambito da Dama"
    assert any(a.startswith("igualar") and b == "igualar" for a, b in es.items())


def test_a_game_is_a_partida():
    """"Game 23" came out "Jogo 23", and "the game continuation" "a continuação do jogo"."""
    from ratica.engine import glossary
    assert dict(glossary("en", "pt"))["game (one played between two players)"] == "partida"
    assert any(b == "partida" for a, b in glossary("es", "pt"))


def test_a_check_is_a_xeque_not_a_cheque():
    """"useless checks" came out "cheques inúteis": a "cheque" is paid at a bank."""
    from ratica.engine import glossary
    terms = dict(glossary("en", "pt"))
    assert terms["check (on the king)"] == "xeque" and terms["checks (on the king)"] == "xeques"


def test_an_extra_pawn_is_a_peao_a_mais():
    """"a pawn down" came out "com um peão para baixo", "extra pawn" "peão extra"."""
    from ratica.engine import glossary
    terms = dict(glossary("en", "pt"))
    assert terms["extra pawn"] == "peão a mais" and terms["a pawn down"] == "com um peão a menos"
