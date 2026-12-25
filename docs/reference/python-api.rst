Python API
==========

This page lists the public Python API of MLNorm 0.1.2. The signatures are read
from the released package (``mlnorm-kit==0.1.2``); the ``[source]`` links point
at the ``v0.1.2`` tag.

The names below are importable from the top-level package::

    from mlnorm import (
        Normalizer, NormalizationResult,
        normalize_tokens_file, normalize_tokens_dir, normalize_dataset,
        get_profile, SUPPORTED_LANGUAGES,
    )

The result types :class:`~mlnorm.models.NormalizedToken`,
:class:`~mlnorm.models.Alignment` and :class:`~mlnorm.models.EditOp` are
documented here because results contain them; import them from
``mlnorm.models`` if you need them for type hints.

Other modules and names in the package (backend classes, ``mlnorm.backend``,
``mlnorm.evaluation``, ``mlnorm.dataset_io``, helpers whose names start with an
underscore, ...) are not part of the documented API of 0.1.2 and may change
without notice. Parameters described below as *not supported in 0.1* or
*experimental* follow the labels in :doc:`../scope`.

The examples assume the dictionary built in the :doc:`../quickstart`
(``dicts/en.normdict.json``).

.. contents:: On this page
   :local:
   :depth: 1

.. currentmodule:: mlnorm

Normalizer
----------

.. autoclass:: Normalizer

   The entry point for normalization. A ``Normalizer`` fixes a default language
   and a backend; the backend is constructed lazily, on the first call that needs
   it, and then reused.

   Constructing a ``Normalizer`` loads nothing. Errors in the backend
   configuration appear on the first call, or earlier with
   :meth:`check_requirements`.

   :param str lang: Language code, one of :data:`SUPPORTED_LANGUAGES`
      (for example ``"en"``, ``"vi"``). Required. ``"auto"`` detects the
      language of each input (**experimental**, needs the ``auto`` extra).
   :param str backend: ``"mfr"``, ``"ufal"`` or ``"llm"``. Required and
      keyword-only: there is no default backend. ``"cascade"`` is
      **experimental**.
   :param dict backend_config: Backend settings, the same keys as the
      ``--backend-config`` YAML file. See :doc:`configuration`.
   :param float bias: Conservativeness bias for the UFAL copy candidate:
      above 1 keeps original tokens more often, below 1 normalizes more.
      ``None`` uses the language profile's value (1.0).
   :param str casing: ``"faithful"`` (default: no casing restoration) or
      ``"restore"`` (**experimental**).
   :param str device: UFAL: torch device such as ``"cpu"`` or ``"cuda"``;
      auto-detected when ``None``.
   :param int batch_size: UFAL: inference batch size. LLM: sentences per
      request, unless ``backend_config`` sets ``batch_sentences``. Default 32.
   :param dict model_map: UFAL: checkpoint to use per language,
      ``{"vi": "hadung1802/ufal-vi"}``. A value is a Hugging Face repository id
      or a local directory. See :doc:`../guides/ufal`.
   :param str cache_dir: UFAL: directory for downloaded checkpoints.
   :param float abstain_below: Keep a changed token unchanged when its score is
      below this value. Scores are on each backend's own scale; see
      :ref:`scores and abstention <guides/input-output:scores and abstention>`.
   :param float abstain_margin: Keep a changed token unchanged when its score
      exceeds the score of keeping it by less than this value. Needs a backend
      that reports that score; refused by the LLM backend in token mode.
   :param bool return_candidates: Keep runner-up candidates on result tokens
      (``alternatives``). Off by default.
   :param bool merge_repair: **Experimental.** Merge-repair heuristic.
   :param bool enhance: **Experimental.** Rule-based clean-up after
      postprocessing.
   :param bool validate_backend_output: Check every backend result against the
      backend contract (default ``True``). Leave it on.
   :raises ValueError: If ``lang`` or ``backend`` is empty.
   :raises TypeError: If ``backend`` is not given.

   With ``backend="ufal"``, ``device``, ``batch_size``, ``model_map`` and
   ``cache_dir`` are passed to the backend only when ``backend_config`` does not
   set the same key; a value in ``backend_config`` wins.

   .. code-block:: python

      from mlnorm import Normalizer

      nz = Normalizer(lang="en", backend="mfr",
                      backend_config={"normdict_paths": {"en": "dicts/en.normdict.json"}})

   .. automethod:: check_requirements

      Check that this configuration can run, before reading any input. The CLI
      runs this check automatically.

      In order, it checks language detection (for ``"auto"``) or the language
      profile and, for raw text, its tokenizer; that the backend supports the
      language; and the backend's own dependencies and configuration (for UFAL,
      the checkpoint and its declared convention; for the LLM, the provider,
      endpoint and token limits).

      :param str lang: Language to check. Defaults to the Normalizer's language.
      :param bool input_is_tokenized: Set it when you will pass pre-tokenized
         input (:meth:`normalize_tokens`). The raw-text segmenter, which such
         input never uses, is then not required.
      :param bool force_token_mode: Set it when you will use the token-slot
         protocol (:meth:`normalize_tokens`), so that the LLM backend checks the
         model's token limits.
      :raises ImportError: An extra is missing; the message names the
         ``pip install`` command.
      :raises ValueError: An unknown language, a language the backend does not
         support, or a backend configuration the run cannot use.

      .. code-block:: python

         nz.check_requirements()                          # raw text
         nz.check_requirements(input_is_tokenized=True,   # token slots
                               force_token_mode=True)

   .. automethod:: warmup

      Construct the backend now and, with ``lang``, load that language's
      resources (dictionary, checkpoint) so that the first normalization does not
      pay for it. With network policy ``auto``, this can download a UFAL
      checkpoint.

      :param str lang: Language whose resources to load. ``None`` only builds the
         backend.

   .. automethod:: normalize

      Normalize one raw string. The text is cleaned (Unicode NFC, whitespace),
      tokenized with the language profile's tokenizer, normalized token by token
      and rebuilt; see :ref:`raw text <guides/input-output:raw text>`.

      :param str text: The raw input.
      :param str lang: Language for this call, overriding the Normalizer's.
      :param bool return_alignment: Also compute ``result.alignment``.
      :param str context_unit: ``"sentence"`` splits the text into sentences at
         ``.``, ``!`` and ``?`` before normalization; ``"whole_input"`` (the
         profiles' default) treats it as one unit.
      :param list collect_alignment: Advanced. A list to which per-sentence
         alignment records (the token-level decisions before reconstruction) are
         appended.
      :param int sentence_offset: Advanced. First sentence number used in
         ``collect_alignment`` records.
      :param context: Document context, used only by LLM string mode, which is
         **not supported in 0.1**. Leave it unset.
      :returns: A :class:`NormalizationResult`. An empty or whitespace-only
         string gives ``text == ""`` and no tokens.
      :raises ValueError: An unsupported language, or a language the backend
         does not support.
      :raises ImportError: A missing extra or segmenter.
      :raises FileNotFoundError: MFR without a dictionary for the language.

      .. literalinclude:: ../examples/02-quickstart.py
         :language: python

      .. literalinclude:: ../examples/expected/02-quickstart.out
         :language: text

   .. automethod:: normalize_batch

      Normalize several raw strings with as few backend calls as possible: all
      texts are tokenized first, and the sentences of each language are sent to
      the backend in one call. This is what lets UFAL batch on the GPU and the
      LLM backend fill its requests; prefer it to calling :meth:`normalize` in a
      loop.

      :param list[str] texts: The raw inputs.
      :param str lang: Language for all texts (``"auto"`` detects per text).
      :param bool return_alignment: Also compute alignments.
      :param str context_unit: As for :meth:`normalize`.
      :param list collect_alignment: Advanced, as for :meth:`normalize`; records
         are numbered consecutively across the batch.
      :param int sentence_offset: Advanced. First sentence number; defaults to
         continuing from ``len(collect_alignment)``.
      :returns: One :class:`NormalizationResult` per input text, in input order,
         including empty texts.
      :raises: As :meth:`normalize`.

      .. code-block:: python

         results = nz.normalize_batch(["u r late", "", "wanna go?"])
         [r.text for r in results]     # ['you are late', '', 'want to go?']

   .. automethod:: normalize_tokens

      Normalize pre-tokenized sentences. Your tokens are used as they are, and
      the output has exactly one value per input token:
      ``len(output[i]) == len(sentences[i])`` for every sentence. See
      :ref:`token slots <guides/input-output:token slots>`.

      :param list[list[str]] sentences: Sentences, each a list of token strings.
      :param str lang: Language for this call.
      :param bool strip_punct: Strip leading and trailing punctuation from each
         token before normalization and reattach it after (``"Trung,"`` is
         normalized as ``"Trung"``).
      :param bool split_sentences: Split long token lists into sub-sentences at
         ``.``, ``!`` and ``?`` before normalization and merge them back.
      :param int max_tokens: Maximum tokens per sentence (or sub-sentence). With
         ``strict=True`` (default) a longer sentence is refused with an error;
         with ``strict=False`` it is copied unchanged.
      :param bool protect_tokens: Copy @mentions, #hashtags, URLs and e-mail
         addresses verbatim, with any backend.
      :param bool build_alignment: Build the per-slot alignment records (default
         ``True``). Set ``False`` to save memory when you only need the tokens.
      :param bool strict: Refuse to fill in a copy for work that did not happen
         (a sentence over ``max_tokens``, a slot without a prediction). Default
         ``True``; keep it.
      :param sentence_ids: Your id for each sentence, unique integers, one per
         sentence. They address the sentences towards the backend and appear as
         ``sentence_id`` in the alignment records. Default: positions.
      :param trace: Advanced. An LLM trace batch, as written by
         ``--llm-trace-dir``. Only the LLM backend can be traced.
      :param list slot_status: An empty list that is filled with one list per
         sentence, one status per slot: ``"ok"``, ``"invalid_utf8"`` or
         ``"incomplete_generation"``. Failures are recorded only by UFAL with
         ``generation_failures: record``.
      :returns: ``(normalized_sentences, alignment_records)``. The first has the
         shape of ``sentences``. The second holds one dict per sentence with
         ``sentence_idx``, ``sentence_id`` (when ``sentence_ids`` was given) and
         ``tokens``: per slot, ``raw_idx``, ``raw``, ``norm``, ``changed``,
         ``score``, ``backend``, ``candidate_source`` and ``abstained``; also
         ``score_kind`` with the LLM setting ``scoring: slot_logprobs``.
      :raises ValueError: Invalid ``sentence_ids`` (wrong count, not integers,
         not unique), or a language the backend does not support.
      :raises mlnorm.backend.BackendContractError: A slot could not be answered,
         or a sentence is longer than ``max_tokens`` under ``strict=True``.

      .. literalinclude:: ../examples/07-tokens.py
         :language: python
         :lines: 1-12

   Not supported in 0.1: ``normalize_document()`` and ``document_session()``
   (LLM document context). ``normalize_oracle()`` is present in the source but
   not part of the documented API; use :meth:`normalize_tokens`.

NormalizationResult
-------------------

.. autoclass:: NormalizationResult

   The result of :meth:`Normalizer.normalize` and
   :meth:`Normalizer.normalize_batch`. You receive it; you do not normally
   construct it.

   .. attribute:: text
      :type: str

      The normalized text. Always authoritative.

   .. attribute:: lang
      :type: str

      The language code used.

   .. attribute:: tokens
      :type: list[NormalizedToken]

      One :class:`~mlnorm.models.NormalizedToken` per input token, in order.

   .. attribute:: alignment
      :type: list[Alignment]

      With ``return_alignment=True``: one :class:`~mlnorm.models.Alignment` per
      token. Input offsets refer to the NFC-normalized, whitespace-cleaned input;
      output offsets refer to :attr:`text`. Empty otherwise.

   .. attribute:: text_source
      :type: str

      ``"reconstruction"``: :attr:`text` was rebuilt from the per-token outputs,
      and :attr:`tokens` fully explain it. This is the case for every supported
      backend in 0.1.2. (``"backend"`` only occurs with LLM string mode, which is
      not supported in 0.1.)

   .. attribute:: alignment_fidelity
      :type: str

      ``"native"`` for every supported backend in 0.1.2: tokens and alignment
      come straight from the token-level decisions.

   .. automethod:: edits

      :returns: The tokens whose :attr:`~mlnorm.models.NormalizedToken.op` is not
         ``COPY``, in order.

   .. automethod:: provenance_summary

      :returns: The number of tokens produced by each backend, such as
         ``{"mfr": 7}``. ``mlnorm normalize --format jsonl`` writes the same
         count as ``provenance``.

   .. literalinclude:: ../examples/06-result.py
      :language: python

   .. literalinclude:: ../examples/expected/06-result.out
      :language: text

Result types
------------

.. currentmodule:: mlnorm.models

.. class:: NormalizedToken

   One token of a :class:`~mlnorm.NormalizationResult`.

   .. attribute:: raw
      :type: str

      The input token (joined, for a merge).

   .. attribute:: output
      :type: str

      The normalized form. ``""`` for a deletion; may contain spaces for a split.

   .. attribute:: op
      :type: EditOp

      How the token was normalized.

   .. attribute:: score
      :type: float

      The backend's score for the chosen output, on that backend's own scale.
      Not a probability that the output is correct.

   .. attribute:: score_kind
      :type: str | None

      What :attr:`score` stands for, with the LLM backend: ``"slot"``,
      ``"response"``, ``"convention"``, ``"placeholder"``, or ``"unavailable"``
      when there is no score and the number is only a filler. ``None`` for MFR
      and UFAL. See :ref:`scores <guides/llm:scores>`.

   .. attribute:: backend
      :type: str

      The backend that produced the output, such as ``"mfr"``.

   .. attribute:: candidate_source
      :type: str

      Who produced the output, for example ``"lookup"``, ``"model"``,
      ``"llm"``, ``"copy"`` or ``"abstention"``. See
      :ref:`provenance <guides/input-output:provenance>`.

   .. attribute:: abstained
      :type: bool

      Whether abstention reverted the token to its input.

   .. attribute:: source
      :type: list[Token]

      The input token(s), with their ``text`` and character offsets ``start``
      and ``end`` in the NFC-normalized input. More than one only for a merge.

   .. attribute:: alternatives
      :type: list[Candidate]

      Runner-up candidates, each with ``text``, ``score`` and ``source``. Filled
      only with ``Normalizer(return_candidates=True)``.

.. class:: Alignment

   Maps a span of the input to a span of the output. All offsets are character
   offsets; ``*_end`` is exclusive.

   .. attribute:: src_start
      :type: int
   .. attribute:: src_end
      :type: int

      The span in the NFC-normalized, whitespace-cleaned input.

   .. attribute:: out_start
      :type: int
   .. attribute:: out_end
      :type: int

      The span in :attr:`NormalizationResult.text <mlnorm.NormalizationResult.text>`.

   .. attribute:: op
      :type: EditOp

      The token's edit operation.

.. class:: EditOp

   An enum. Use ``.value`` for its string.

   .. attribute:: COPY

      The token is unchanged.

   .. attribute:: SUB

      The token was replaced by another word.

   .. attribute:: SPLIT

      One token became several words (``wanna`` → ``want to``).

   .. attribute:: MERGE

      Several tokens became one.

   .. attribute:: DELETE

      The token was removed.

.. currentmodule:: mlnorm

Files and directories
---------------------

.. autofunction:: normalize_tokens_file

   Normalize one ``.tokens.jsonl`` file: JSON Lines with one sentence per line,
   ``{"sentence_idx": N, "tokens": [...]}``. Each output record is its input
   record with ``tokens`` replaced; other fields are kept. The file is processed
   in batches, and the output is written to a temporary file and renamed only
   when the whole input succeeded. This is the Python form of
   ``mlnorm normalize-tokens --input ... --output ...``.

   :param Normalizer nz: A configured Normalizer.
   :param str input_path: The input file.
   :param str output_path: The output file. It must not be the input file.
   :param str lang: Language for this run.
   :param bool strip_punct: As for :meth:`Normalizer.normalize_tokens`.
   :param bool split_sentences: As for :meth:`Normalizer.normalize_tokens`.
   :param int max_tokens: As for :meth:`Normalizer.normalize_tokens`. Prefer
      ``batch_tokens`` to bound memory.
   :param bool protect_tokens: As for :meth:`Normalizer.normalize_tokens`.
   :param str order: ``"input"`` (default) streams in file order and refuses a
      ``sentence_idx`` that goes backwards; ``"sentence-idx"`` buffers the file
      and sorts it.
   :param int batch_sentences: Maximum records per backend call (default 2000).
   :param int batch_tokens: Maximum tokens per backend call (default 200000).
   :param report: Advanced. A ``FileReport`` that is filled in with per-file
      counts.
   :param bool require_ids: Refuse records without their own ``sentence_idx``,
      and refuse sorting.
   :param trace: Advanced. An LLM trace writer (``--llm-trace-dir``).
   :param str checkpoint: Path of a **new** checkpoint file; each finished batch
      is committed there so that a failed run can be resumed.
   :param str resume_checkpoint: A checkpoint of an earlier attempt of this same
      file. It is verified against the input, output path, options and backend
      settings before any inference; its records are restored without inference.
      Needs ``checkpoint``.
   :param checkpoint_identity: Advanced, used by the CLI. The settings that must
      match on resume; derived from the Normalizer by default.
   :param on_restored: Advanced, used by the CLI.
   :param checkpoint_trace_ref: Advanced, used by the CLI.
   :returns: The number of records written.
   :raises FileNotFoundError: The input file does not exist.
   :raises ValueError: Input and output are the same file.
   :raises mlnorm.runners.TokenJsonlError: A record breaks the format or the id
      rules (it names the file and line). A subclass of ``ValueError``.

   .. literalinclude:: ../examples/07-tokens.py
      :language: python
      :lines: 13-

   .. literalinclude:: ../examples/expected/07-tokens.out
      :language: text

.. autofunction:: normalize_tokens_dir

   Normalize every file matching ``glob_pattern`` under ``input_dir`` and
   mirror the layout under ``output_dir``. The backend is loaded once. Each file
   follows the contract of :func:`normalize_tokens_file`. Checkpoints are not
   available in directory mode.

   :param Normalizer nz: A configured Normalizer.
   :param str input_dir: The input tree.
   :param str output_dir: The output tree. It must not overlap the input tree.
   :param str glob_pattern: Which files to process (default
      ``"**/*.tokens.jsonl"``).
   :param str on_no_match: ``"error"`` (default) or ``"warn"`` when the
      pattern matches nothing.
   :param list reports: Advanced. A list to which one ``FileReport`` per file is
      appended.
   :returns: The total number of records written.
   :raises FileNotFoundError: The input directory does not exist, or nothing
      matches and ``on_no_match="error"``.
   :raises ValueError: The input and output trees overlap, or an output would be
      written onto an input.

   The other parameters are those of :func:`normalize_tokens_file`.

.. autofunction:: normalize_dataset

   Normalize every file of one format in a directory tree and write the results
   under ``output_dir`` with the same layout and file names. This is the Python
   form of ``mlnorm normalize-dataset``; see :doc:`../guides/datasets` for the
   formats and their encodings.

   :param Normalizer nz: A configured Normalizer.
   :param str input_dir: The input tree.
   :param str output_dir: The output tree.
   :param str file_format: ``"text"``, ``"csv"`` or ``"conllu"``.
      ``"vlsp-txt"`` is **experimental**.
   :param str text_field: CSV: the column to normalize (default ``"text"``).
   :param bool token_level: CoNLL-U: normalize the FORM column as token slots
      and rebuild ``# text`` afterwards, instead of normalizing ``# text``.
   :param bool split_sentences: Split long text into sentences before
      normalization and join the results.
   :param bool save_alignment: Write a ``<name>.alignment.jsonl`` file with the
      per-token decisions next to each output file.
   :param str lang: Language for this run.
   :returns: The number of records normalized.
   :raises ValueError: An unknown ``file_format``.

   .. literalinclude:: ../examples/09-dataset.py
      :language: python

   .. literalinclude:: ../examples/expected/09-dataset.out
      :language: text

Language profiles
-----------------

.. autodata:: SUPPORTED_LANGUAGES
   :no-value:

   The 17 language codes, as a list:
   ``en es hr da de it nl sl sr tr iden trde id vi ja ko th``. See
   :doc:`languages`.

.. autofunction:: get_profile

   Return the language profile for a code: the tokenizer, casing and UFAL
   checkpoint used for that language. Read-only information; you do not need it
   to normalize.

   :param str lang: A language code.
   :param float bias: Override the profile's bias.
   :param str casing: Override the casing mode (``"faithful"`` or ``"restore"``).
   :param str context_unit: Override the context unit (``"whole_input"`` or
      ``"sentence"``).
   :returns: A frozen ``LangProfile`` with fields such as ``lang``,
      ``tokenizer``, ``lowercase``, ``model`` and ``encoder_max_length``.
   :raises ValueError: An unsupported language code.

   .. code-block:: python

      from mlnorm import get_profile
      p = get_profile("vi")
      p.tokenizer, p.model     # ('whitespace_social', 'hadung1802/ufal-vi')

Exceptions
----------

MLNorm raises standard exceptions with messages that say what to do. Most of
its own exception classes derive from ``ValueError`` or ``RuntimeError``, so you
can catch those. The ones you are most likely to meet:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Exception
     - When
   * - ``ImportError``
     - An extra or segmenter is missing; the message names the install command.
   * - ``ValueError``
     - An unknown language or backend, invalid options, an unusable backend
       configuration (for example LLM without its token limits).
   * - ``FileNotFoundError``
     - MFR without a dictionary for the language; a missing input file or
       directory.
   * - ``mlnorm.runners.TokenJsonlError`` (``ValueError``)
     - A ``.tokens.jsonl`` record breaks the format or the id rules.
   * - ``mlnorm.backends.ufal.conventions.UfalConventionError`` (``ValueError``)
     - A UFAL checkpoint has no declared convention, or a declaration is
       incomplete or conflicting.
   * - ``mlnorm.checkpoint.CheckpointError`` (``ValueError``)
     - A checkpoint cannot be resumed: it does not match the run, or is damaged.
   * - ``mlnorm.backend.BackendContractError`` (``ValueError``)
     - A backend could not answer every slot, or returned output that breaks the
       token-slot contract (including an invalid LLM reply after recovery).

See :doc:`../troubleshooting` for the messages and what to do.
