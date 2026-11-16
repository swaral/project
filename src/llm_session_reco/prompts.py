"""Prompt construction for controlled LLM recommendation experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re


PROMPT_VARIANT_INSTRUCTION_TEMPLATES: dict[str, tuple[str, ...]] = {
    "baseline_scores_v1": (
        "Assign one relevance score from 0 to 100 to every candidate",
        "position according to how likely the user is to interact with that",
        "{noun} next. Higher scores mean stronger recommendations.",
    ),
    "wording_direct_v1": (
        "Give a direct next-item relevance score from 0 to 100 for every",
        "candidate position. Higher scores indicate that the user is more",
        "likely to interact with that {noun} next.",
    ),
    "wording_preference_v1": (
        "Estimate how well each candidate matches the user's {noun} preferences",
        "for the next interaction. Assign a score from 0 to 100, where higher",
        "scores mean a stronger match.",
    ),
    "wording_detailed_v1": (
        "Carefully compare the user's chronological history with every",
        "candidate and assign a score from 0 to 100 for likely next interaction.",
        "Use higher scores for stronger recommendations.",
    ),
    # Addendum v8: seven prompts that differ in reasoning strategy, not just
    # wording. Each is used alongside baseline_scores_v1 as an ensemble member.
    "next_step_v2": (
        "Look at the last few {noun}s the user chose. Score each candidate",
        "from 0 to 100 by how naturally it would come right after them, like",
        "the next part of a series or the obvious follow-up.",
    ),
    "long_term_taste_v2": (
        "Look at the whole history and find what the user likes again and",
        "again (type, style, theme). Score each candidate from 0 to 100 by how",
        "well it fits that lasting taste.",
    ),
    "closest_match_v2": (
        "For each candidate, find the one {noun} in the history it is most",
        "like. Score each candidate from 0 to 100 by how close that match is.",
    ),
    "rule_out_rank_v2": (
        "First give low scores (below 30) to candidates that clearly do not fit",
        "this user. Then score the remaining candidates from 30 to 100 by how",
        "well they fit.",
    ),
    "preference_enjoy_v2": (
        "Based on the user's history, how much would this user enjoy each",
        "candidate? Score from 0 (would not enjoy it) to 100 (would love it).",
    ),
    "preference_pick_now_v2": (
        "Imagine you are this user and you just chose the {noun}s above. How",
        "much would you want to pick each candidate next? Score from 0 (not at",
        "all) to 100 (right away).",
    ),
    "skip_risk_v2": (
        "For each candidate, think about how likely the user would skip or",
        "ignore it. Give 100 to candidates they would almost surely NOT skip,",
        "and 0 to ones they would surely skip.",
    ),
}

#: Experiment 1 (Addendum v8): the anchor prompt plus the seven strategy prompts.
STRATEGY_PROMPT_SET: tuple[str, ...] = (
    "baseline_scores_v1",
    "next_step_v2",
    "long_term_taste_v2",
    "closest_match_v2",
    "rule_out_rank_v2",
    "preference_enjoy_v2",
    "preference_pick_now_v2",
    "skip_risk_v2",
)

# Backward-compatible alias for the pre-multi-domain name.
PROMPT_VARIANT_INSTRUCTIONS = PROMPT_VARIANT_INSTRUCTION_TEMPLATES


#: Experiment 6 (Addendum v28): the eight strategy prompts asking for one
#: candidate letter instead of 20 scores. The model's probability for each
#: letter becomes that candidate's score (run_ensemble.py --answer-format).
CHOICE_INSTRUCTION_TEMPLATES: dict[str, tuple[str, ...]] = {
    "baseline_scores_v1": (
        "Which candidate is the user most likely to interact with next?",
    ),
    "next_step_v2": (
        "Look at the last few {noun}s the user chose. Which candidate would most",
        "naturally come right after them, like the next part of a series or the",
        "obvious follow-up?",
    ),
    "long_term_taste_v2": (
        "Look at the whole history and find what the user likes again and again",
        "(type, style, theme). Which candidate best fits that lasting taste?",
    ),
    "closest_match_v2": (
        "For each candidate, find the one {noun} in the history it is most like.",
        "Which candidate has the closest match?",
    ),
    "rule_out_rank_v2": (
        "First rule out the candidates that clearly do not fit this user. Of the",
        "remaining candidates, which fits best?",
    ),
    "preference_enjoy_v2": (
        "Based on the user's history, which candidate would this user enjoy most?",
    ),
    "preference_pick_now_v2": (
        "Imagine you are this user and you just chose the {noun}s above. Which",
        "candidate would you pick next?",
    ),
    "skip_risk_v2": (
        "Which candidate is the user least likely to skip or ignore?",
    ),
}

#: Answer formats: 20 written scores, or one letter whose probabilities score
#: the candidates (letters A, B, ... from the top, or reversed for the
#: label-bias check of Addendum v28).
ANSWER_FORMATS: tuple[str, ...] = ("scores", "choice", "choice_reversed")


def choice_labels(candidate_count: int, *, reverse: bool = False) -> list[str]:
    """Letter label for each presented position."""

    if not 1 <= candidate_count <= 26:
        raise ValueError("choice answers need between 1 and 26 candidates")
    letters = [chr(ord("A") + i) for i in range(candidate_count)]
    return letters[::-1] if reverse else letters


CONTEXT_VARIANT_DESCRIPTION_TEMPLATES: dict[str, str] = {
    "context_title_v1": "{noun} titles only",
    "context_genre_v1": "{noun} titles and genres",
    "context_rich_v1": "{noun} titles, genres, and release year",
    # Addendum v8: four-field variants built from the datasets only
    # (fields come from context_features.ContextFeatureBuilder).
    "context_content_v2": "{noun} title, genres, series, and year",
    "context_crowd_v2": "{noun} title, average rating, audience size, and rating trend",
    "context_personal_v2": (
        "{noun} title, the user's own rating, how recent it is, and which of the "
        "user's most frequent genres it shares"
    ),
    "context_collab_v2": (
        "{noun} title, the past {noun} it is most often chosen with by other users, "
        "how strong that link is compared with the other candidates, and the recent "
        "past {noun} it most often follows"
    ),
    # Addendum v27 (Experiment 4): the co-purchase fields plus the evidence rule.
    "context_evidence_v1": (
        "{noun} title, the past {noun} it is most often chosen with by other users, "
        "how strong that link is compared with the other candidates, the recent past "
        "{noun} it most often follows, and an evidence score from 0 to 7 (2 points per "
        "link level: strong 3, medium 2, weak 1, none 0; plus 1 if it follows a recent "
        "past {noun}); a higher evidence score means more evidence from other users"
    ),
    # Addendum v28 (Experiment 5): the same fields, plus a guidance sentence
    # after the instruction (CONTEXT_INSTRUCTION_SUFFIXES).
    "context_evidence_v2": (
        "{noun} title, the past {noun} it is most often chosen with by other users, "
        "how strong that link is compared with the other candidates, the recent past "
        "{noun} it most often follows, and an evidence score from 0 to 7 (2 points per "
        "link level: strong 3, medium 2, weak 1, none 0; plus 1 if it follows a recent "
        "past {noun}); a higher evidence score means more evidence from other users"
    ),
    # Addendum v29 (Experiment 7): the context_collab_v2 fields (no score),
    # plus a strict sentence in words after the instruction
    # (CONTEXT_INSTRUCTION_SUFFIXES).
    "context_evidence_v3": (
        "{noun} title, the past {noun} it is most often chosen with by other users, "
        "how strong that link is compared with the other candidates, and the recent "
        "past {noun} it most often follows"
    ),
    # Addendum v32 (Experiment 8): the grounding fields, plus the user's own
    # rating of each recent history item.
    "context_collab_rated_v1": (
        "for past {noun}s: title and the user's own rating; for candidates: title, "
        "the past {noun} it is most often chosen with by other users, how strong that "
        "link is compared with the other candidates, and the recent past {noun} it "
        "most often follows"
    ),
    # Addendum v35 (Experiment 9b): the grounding with its counts.
    "context_collab_v3": (
        "{noun} title, and for candidates: the past {noun}s most often chosen with it by "
        "other users (how many users chose both, out of how many chose the candidate), "
        "how many of the user's recent {noun}s are chosen with it at all, how strong the "
        "link is compared with the other candidates, and the recent past {noun} it most "
        "often directly follows (how many times)"
    ),
    # Addendum v37 (Experiment 10g): the same counts with every title hidden.
    "context_collab_v3_anon": (
        "{noun} number only (titles are hidden), and for candidates: the past {noun}s most often "
        "chosen with it by other users (how many users chose both, out of how many chose the "
        "candidate), how many of the user's recent {noun}s are chosen with it at all, how strong "
        "the link is compared with the other candidates, and the recent past {noun} it most "
        "often directly follows (how many times)"
    ),
    # Addendum v15 (Experiment 2b): two more semantic variants.
    "context_subgenre_v2": (
        "{noun} title, its sub-genre, the wider category that sub-genre belongs to, "
        "and how many of the user's recent {noun}s share that sub-genre"
    ),
    "context_format_v2": (
        "{noun} title, its format, its listed price, and whether that price is low, "
        "mid or high for this catalog"
    ),
}

#: Context variants whose fields are supplied by the caller via ``item_fields``.
FIELD_CONTEXT_VARIANTS: frozenset[str] = frozenset({
    "context_content_v2", "context_crowd_v2", "context_personal_v2", "context_collab_v2",
    "context_subgenre_v2", "context_format_v2", "context_evidence_v1", "context_evidence_v2",
    "context_evidence_v3",
    "context_collab_rated_v1", "context_collab_v3", "context_collab_v3_anon",
})

#: Lines added after every prompt's instruction for a context (Addendum v28).
CONTEXT_INSTRUCTION_SUFFIXES: dict[str, tuple[str, ...]] = {
    "context_evidence_v2": (
        "Each candidate has an evidence_score from 0 to 7 showing how strongly other",
        "users connect it to this user's {noun}s. It is usually a good idea to give",
        "this score a lot of weight, because it reflects what similar users actually",
        "chose. When candidates have similar scores, consider which title fits the",
        "user's history best.",
    ),
    # Addendum v29: the evidence rule in words, strict, for one-letter answers.
    "context_evidence_v3": (
        "Use the evidence about other users strictly. A candidate with link=strong",
        "that also follows one of the user's recent {noun}s has the strongest",
        "evidence; next comes link=strong without follows; then link=medium with",
        "follows; then link=medium; then link=weak with follows; then link=weak;",
        "candidates with link=none have no evidence. You must choose a candidate",
        "from the strongest evidence group that is present. If several candidates",
        "are in that group, choose the one whose title fits the user's history best.",
    ),
}

#: Experiment 2b (Addendum v15): the semantic contexts. The co-purchase
#: context (context_collab_v2) is retired from runs; its code stays so the
#: earlier Experiment 2 results can be reproduced.
SEMANTIC_CONTEXT_SET: tuple[str, ...] = (
    "context_content_v2",
    "context_crowd_v2",
    "context_personal_v2",
    "context_subgenre_v2",
    "context_format_v2",
)

# Backward-compatible alias, rendered with the default domain noun ("movie").
CONTEXT_VARIANT_DESCRIPTIONS: dict[str, str] = {
    variant_id: template.format(noun="movie")
    for variant_id, template in CONTEXT_VARIANT_DESCRIPTION_TEMPLATES.items()
}


@dataclass(frozen=True)
class RenderedPrompt:
    """The exact messages sent to an LLM for one trial."""

    variant_id: str
    system_message: str
    user_message: str
    context_variant_id: str = "context_title_v1"

    def to_dict(self) -> dict[str, str]:
        return {
            "variant_id": self.variant_id,
            "system_message": self.system_message,
            "user_message": self.user_message,
            "context_variant_id": self.context_variant_id,
        }


def _title(item_id: int, item_titles: Mapping[int, str]) -> str:
    if item_id not in item_titles:
        raise KeyError(f"No title is available for item_id={item_id}")
    return str(item_titles[item_id]).replace("\r", " ").replace("\n", " ").strip()


def _genre(item_id: int, item_genres: Mapping[int, str]) -> str:
    if item_id not in item_genres:
        raise KeyError(f"No genre metadata is available for item_id={item_id}")
    value = str(item_genres[item_id]).replace("\r", " ").replace("\n", " ").strip()
    return value or "(unknown)"


def _release_year(title: str) -> str:
    match = re.search(r"\((\d{4})\)\s*$", title)
    return match.group(1) if match else "unknown"


def _item_line(
    index: int,
    item_id: int,
    item_titles: Mapping[int, str],
    *,
    context_variant_id: str,
    item_genres: Mapping[int, str] | None,
    fields: Mapping[int, str] | None = None,
) -> str:
    title = _title(item_id, item_titles)
    if context_variant_id in FIELD_CONTEXT_VARIANTS:
        # Items without fields (older history beyond the window) show the title only.
        extra = fields.get(item_id) if fields else None
        return f"{index}. title={title}" + (f"; {extra}" if extra else "")
    if context_variant_id == "context_title_v1":
        context = f"title={title}"
    else:
        if item_genres is None:
            raise ValueError(
                f"item_genres is required for context variant {context_variant_id}"
            )
        genre = _genre(item_id, item_genres)
        context = f"title={title}; genres={genre}"
        if context_variant_id == "context_rich_v1":
            context += f"; release_year={_release_year(title)}"
    return f"{index}. {context}"


def render_baseline_prompt(
    prefix_item_ids: Sequence[int],
    candidate_item_ids: Sequence[int],
    item_titles: Mapping[int, str],
    *,
    variant_id: str = "baseline_scores_v1",
    context_variant_id: str = "context_title_v1",
    item_genres: Mapping[int, str] | None = None,
    domain_noun: str = "movie",
    item_fields: tuple[Mapping[int, str], Mapping[int, str]] | None = None,
    answer_format: str = "scores",
) -> RenderedPrompt:
    """Render the fixed, neutral baseline recommendation prompt.

    The target item is intentionally not an argument. Only the session prefix
    and candidate pool are rendered, so the target cannot leak into the prompt.
    Candidate order is preserved exactly as supplied by Step 3.

    ``answer_format`` "scores" asks for 20 scores in JSON; "choice" and
    "choice_reversed" label the candidates with letters and ask for one letter
    (Addendum v28), whose probabilities the runner turns into scores.
    """

    prefix = [int(item_id) for item_id in prefix_item_ids]
    candidates = [int(item_id) for item_id in candidate_item_ids]
    if not prefix:
        raise ValueError("prefix_item_ids cannot be empty")
    if not candidates:
        raise ValueError("candidate_item_ids cannot be empty")
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidate_item_ids must be unique")
    if variant_id not in PROMPT_VARIANT_INSTRUCTION_TEMPLATES:
        supported = ", ".join(sorted(PROMPT_VARIANT_INSTRUCTION_TEMPLATES))
        raise ValueError(
            f"Unknown prompt variant {variant_id!r}; supported variants: {supported}"
        )
    if context_variant_id not in CONTEXT_VARIANT_DESCRIPTION_TEMPLATES:
        supported = ", ".join(sorted(CONTEXT_VARIANT_DESCRIPTION_TEMPLATES))
        raise ValueError(
            f"Unknown context variant {context_variant_id!r}; supported variants: {supported}"
        )
    if answer_format not in ANSWER_FORMATS:
        raise ValueError(f"answer_format must be one of {ANSWER_FORMATS}")
    choice = answer_format != "scores"
    if choice and variant_id not in CHOICE_INSTRUCTION_TEMPLATES:
        raise ValueError(f"prompt variant {variant_id!r} has no choice instruction")
    candidate_count = len(candidates)
    labels = (choice_labels(candidate_count, reverse=answer_format == "choice_reversed")
              if choice else list(range(1, candidate_count + 1)))
    field_context = context_variant_id in FIELD_CONTEXT_VARIANTS
    if field_context and item_fields is None:
        raise ValueError(f"item_fields is required for context variant {context_variant_id}")
    history_fields, candidate_fields = item_fields if field_context else (None, None)

    history_lines = [
        _item_line(
            index,
            item_id,
            item_titles,
            context_variant_id=context_variant_id,
            item_genres=item_genres,
            fields=history_fields,
        )
        for index, item_id in enumerate(prefix, start=1)
    ]
    candidate_lines = [
        _item_line(
            index,
            item_id,
            item_titles,
            context_variant_id=context_variant_id,
            item_genres=item_genres,
            fields=candidate_fields,
        )
        for index, item_id in zip(labels, candidates)
    ]
    evidence = (
        "the item information shown and the history"
        if field_context
        else f"the {domain_noun} titles and history"
    )

    system_message = (
        f"You are a precise next-item {domain_noun} recommendation system. "
        "Rank only the numbered candidate positions and follow the requested "
        "JSON format exactly."
    )
    templates = CHOICE_INSTRUCTION_TEMPLATES if choice else PROMPT_VARIANT_INSTRUCTION_TEMPLATES
    instruction_lines = [
        line.format(noun=domain_noun)
        for line in (*templates[variant_id], *CONTEXT_INSTRUCTION_SUFFIXES.get(context_variant_id, ()))
    ]
    context_description = CONTEXT_VARIANT_DESCRIPTION_TEMPLATES[
        context_variant_id
    ].format(noun=domain_noun)
    if choice:
        system_message = (
            f"You are a precise next-item {domain_noun} recommendation system. "
            "Choose one candidate and answer with its letter only."
        )
        return RenderedPrompt(
            variant_id=variant_id,
            system_message=system_message,
            user_message="\n".join(
                [
                    f"The following {domain_noun}s were previously interacted with by the user,",
                    "listed in chronological order:",
                    "",
                    *history_lines,
                    "",
                    f"Item context format: {context_description}.",
                    "",
                    *instruction_lines,
                    "",
                    f"Candidates (exactly {candidate_count}, each labelled with a letter):",
                    *candidate_lines,
                    "",
                    "Rules:",
                    "- Answer with the letter of exactly one candidate.",
                    f"- Use only {evidence}; do not choose by the letter or the position in the list.",
                    "- Return only the letter, with no other text.",
                ]
            ),
            context_variant_id=context_variant_id,
        )
    user_message = "\n".join(
        [
            f"The following {domain_noun}s were previously interacted with by the user,",
            "listed in chronological order:",
            "",
            *history_lines,
            "",
            f"Item context format: {context_description}.",
            "",
            *instruction_lines,
            "",
            f"Candidate positions to rank (exactly {candidate_count} candidates):",
            *candidate_lines,
            "",
            "Rules:",
            f"- Return exactly {candidate_count} numeric scores in the scores array.",
            f"- Array entry 1 scores candidate position 1, entry 2 scores position 2, and so on through position {candidate_count}.",
            f"- Use only {evidence} for relevance; do not use the position number as the score.",
            "- Score every candidate; do not stop early or return a top-k answer.",
            "- Return only one JSON object; do not use Markdown or explanations.",
            "- The JSON object must have exactly this shape:",
            '{"scores": [50, 25, 75]}',
            "- The example above only illustrates the key name; for this request, "
            f"the scores array must contain all {candidate_count} numeric scores.",
        ]
    )
    return RenderedPrompt(
        variant_id=variant_id,
        system_message=system_message,
        user_message=user_message,
        context_variant_id=context_variant_id,
    )
