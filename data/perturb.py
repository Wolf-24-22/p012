"""Controlled perturbation generator producing hard negatives and true positives.

Non-equivalent families (label = 0):
  1. negation     - not / never / no longer / un- prefixes
  2. numeric      - changed number, port, version, threshold, or percentage
  3. date_time    - changed year, month, weekday, or time window
  4. unit         - changed measurement unit without converting the scalar
  5. entity_swap  - swapped named entity (language, drug, city, cloud, DB)
  6. quantifier   - changed scope/quantifier (all/some/none, at least/at most)
  7. antonym      - swapped directional/polar antonym

Equivalence-preserving rewrite families (label = 1):
  1. eq_number_word - digit <-> spelled-out number ("2" <-> "two")
  2. eq_unit_conv   - equivalent physical conversion ("1 km" <-> "1000 m")
  3. eq_word_order  - clause reorder / paraphrase
  4. eq_double_neg  - natural meaning-preserving double negation

Note: Evaluation pairs on the held-out handwritten set MUST be written
differently from these templates so the verifier is never graded on its own
generator templates.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from data import PromptPair


@dataclass(frozen=True)
class SeedSpec:
    """Base prompt paired with minimally edited hard-negative and positive variants."""

    seed_id: str
    base: str
    family: str
    variant: str
    label: int  # 0 or 1


# Diverse seed bank covering coding, DevOps, science, medicine, finance, math, cooking, history.
# Each tuple is (seed_id, prompt_a, prompt_b).
_NEGATION_SEEDS: list[tuple[str, str, str]] = [
    ("neg_01", "How do I enable HTTP to HTTPS redirects in Nginx?", "How do I not enable HTTP to HTTPS redirects in Nginx?"),
    ("neg_02", "Should I encrypt backups stored in Amazon S3?", "Should I never encrypt backups stored in Amazon S3?"),
    ("neg_03", "Does Python support multithreading for I/O-bound tasks?", "Does Python no longer support multithreading for I/O-bound tasks?"),
    ("neg_04", "Is it safe to commit environment files to a public repository?", "Is it unsafe to commit environment files to a public repository?"),
    ("neg_05", "Can PostgreSQL tables enforce foreign key constraints?", "Can PostgreSQL tables not enforce foreign key constraints?"),
    ("neg_06", "How do you make a Docker container restart automatically?", "How do you stop a Docker container from restarting automatically?"),
    ("neg_07", "Is this TLS certificate chain considered valid by browsers?", "Is this TLS certificate chain considered invalid by browsers?"),
    ("neg_08", "Will adding an index improve read query latency on large tables?", "Will adding an index not improve read query latency on large tables?"),
    ("neg_09", "Are pandas DataFrame rows always aligned by index during arithmetic?", "Are pandas DataFrame rows never aligned by index during arithmetic?"),
    ("neg_10", "Should patients take ibuprofen with food to protect the stomach?", "Should patients avoid taking ibuprofen with food?"),
    ("neg_11", "Does the REST API endpoint require bearer token authentication?", "Does the REST API endpoint no longer require bearer token authentication?"),
    ("neg_12", "Is SQLite suitable for concurrent write-heavy workloads?", "Is SQLite unsuitable for concurrent write-heavy workloads?"),
]

_NUMERIC_SEEDS: list[tuple[str, str, str]] = [
    ("num_01", "What is the default port used by PostgreSQL? Hint: 5432.", "What is the default port used by PostgreSQL? Hint: 5433."),
    ("num_02", "How do I configure a 30 second timeout in Nginx?", "How do I configure a 60 second timeout in Nginx?"),
    ("num_03", "Calculate 15 percent compound interest on $1000 over 3 years.", "Calculate 15 percent compound interest on $1000 over 5 years."),
    ("num_04", "Give me a 7 day vegetarian meal plan under 1800 calories.", "Give me a 7 day vegetarian meal plan under 2200 calories."),
    ("num_05", "Explain how HTTP status code 401 differs from 403.", "Explain how HTTP status code 404 differs from 403."),
    ("num_06", "Write a Python function to split a list into chunks of size 4.", "Write a Python function to split a list into chunks of size 8."),
    ("num_07", "Summarize the key changes introduced in Python 3.11.", "Summarize the key changes introduced in Python 3.12."),
    ("num_08", "What is the recommended dosage for a 70 kg adult?", "What is the recommended dosage for a 50 kg adult?"),
    ("num_09", "Set Kubernetes liveness probe failureThreshold to 3.", "Set Kubernetes liveness probe failureThreshold to 5."),
    ("num_10", "How many bits are in an IPv4 address with a /24 subnet mask?", "How many bits are in an IPv4 address with a /16 subnet mask?"),
    ("num_11", "Train a neural network with a learning rate of 0.001.", "Train a neural network with a learning rate of 0.01."),
    ("num_12", "Compute the monthly payment on a 15 year fixed mortgage.", "Compute the monthly payment on a 30 year fixed mortgage."),
]

_DATE_TIME_SEEDS: list[tuple[str, str, str]] = [
    ("dt_01", "What was the annual US inflation rate in 2022?", "What was the annual US inflation rate in 2024?"),
    ("dt_02", "Who won the FIFA World Cup in 2018?", "Who won the FIFA World Cup in 2022?"),
    ("dt_03", "List public holidays in India during March.", "List public holidays in India during October."),
    ("dt_04", "What are the market trading hours in New York on Monday?", "What are the market trading hours in New York on Sunday?"),
    ("dt_05", "Schedule a cron job that runs every day at 2:00 AM.", "Schedule a cron job that runs every day at 2:00 PM."),
    ("dt_06", "Summarize major AI research breakthroughs from Q1 2024.", "Summarize major AI research breakthroughs from Q4 2024."),
    ("dt_07", "What happened on July 4, 1776 in American history?", "What happened on July 14, 1789 in French history?"),
    ("dt_08", "Show the quarterly revenue trend for Apple in 2021.", "Show the quarterly revenue trend for Apple in 2023."),
    ("dt_09", "When is the tax filing deadline for the 2023 fiscal year?", "When is the tax filing deadline for the 2025 fiscal year?"),
    ("dt_10", "Give me a weather packing checklist for Tokyo in January.", "Give me a weather packing checklist for Tokyo in July."),
    ("dt_11", "Configure database snapshots to run every 6 hours.", "Configure database snapshots to run every 6 days."),
    ("dt_12", "What were the top Python web frameworks in 2019?", "What were the top Python web frameworks in 2025?"),
]

_UNIT_SEEDS: list[tuple[str, str, str]] = [
    ("unit_01", "Convert 10 km into miles for a running route.", "Convert 10 cm into miles for a running route."),
    ("unit_02", "How long does it take to bake potatoes at 200 C?", "How long does it take to bake potatoes at 200 F?"),
    ("unit_03", "Check whether 500 MB fits inside the free tier limit.", "Check whether 500 GB fits inside the free tier limit."),
    ("unit_04", "Add 2 tsp of vanilla extract to the pancake batter.", "Add 2 tbsp of vanilla extract to the pancake batter."),
    ("unit_05", "My API latency p95 is 120 ms under peak traffic.", "My API latency p95 is 120 s under peak traffic."),
    ("unit_06", "Estimate shipping cost for a parcel weighing 5 kg.", "Estimate shipping cost for a parcel weighing 5 lb."),
    ("unit_07", "Calculate energy consumption for a 100 W bulb running overnight.", "Calculate energy consumption for a 100 kW bulb running overnight."),
    ("unit_08", "Design a beam supporting a load of 50 N per meter.", "Design a beam supporting a load of 50 kN per meter."),
    ("unit_09", "Store the audio sample rate at 44 kHz.", "Store the audio sample rate at 44 Hz."),
    ("unit_10", "Limit container memory usage to 512 MiB.", "Limit container memory usage to 512 GiB."),
    ("unit_11", "What pressure corresponds to 10 bar inside a pipe?", "What pressure corresponds to 10 psi inside a pipe?"),
    ("unit_12", "Set the retry sleep interval to 250 microseconds.", "Set the retry sleep interval to 250 milliseconds."),
]

_ENTITY_SEEDS: list[tuple[str, str, str]] = [
    ("ent_01", "Compare garbage collection in Java versus manual memory management.", "Compare garbage collection in Go versus manual memory management."),
    ("ent_02", "List common side effects of ibuprofen for adults.", "List common side effects of aspirin for adults."),
    ("ent_03", "How do I deploy a static website on AWS S3?", "How do I deploy a static website on Google Cloud Storage?"),
    ("ent_04", "What is the capital and population of France?", "What is the capital and population of Germany?"),
    ("ent_05", "Explain indexing internals in PostgreSQL databases.", "Explain indexing internals in MySQL databases."),
    ("ent_06", "How do I manage async state inside React hooks?", "How do I manage async state inside Vue composables?"),
    ("ent_07", "Summarize the plot and themes of Hamlet.", "Summarize the plot and themes of Macbeth."),
    ("ent_08", "Configure TLS termination on an Nginx reverse proxy.", "Configure TLS termination on a Caddy reverse proxy."),
    ("ent_09", "What visa is needed for tourists visiting Japan?", "What visa is needed for tourists visiting South Korea?"),
    ("ent_10", "Write a pytest fixture to mock a Redis client.", "Write a pytest fixture to mock a Kafka client."),
    ("ent_11", "Explain the difference between Visa and Mastercard chargebacks.", "Explain the difference between Amex and Mastercard chargebacks."),
    ("ent_12", "Optimize matrix multiplication kernels in PyTorch.", "Optimize matrix multiplication kernels in JAX."),
]

_QUANTIFIER_SEEDS: list[tuple[str, str, str]] = [
    ("qnt_01", "Do all Python dictionaries preserve insertion order?", "Do some Python dictionaries preserve insertion order?"),
    ("qnt_02", "List countries that have no landlocked borders.", "List countries that have at least one landlocked border."),
    ("qnt_03", "Are none of the HTTP GET endpoints expected to mutate state?", "Are all of the HTTP GET endpoints expected to mutate state?"),
    ("qnt_04", "Require at least 2 approvals before merging a pull request.", "Require at most 2 approvals before merging a pull request."),
    ("qnt_05", "Does every prime number greater than 2 turn out odd?", "Does any prime number greater than 2 turn out even?"),
    ("qnt_06", "Filter users who always log in using two-factor authentication.", "Filter users who sometimes log in using two-factor authentication."),
    ("qnt_07", "Return products whose rating is strictly more than 4 stars.", "Return products whose rating is at least 4 stars."),
    ("qnt_08", "Delete duplicate rows only when all columns match.", "Delete duplicate rows when any column matches."),
    ("qnt_09", "Check if every unit test in the CI pipeline passed.", "Check if most unit tests in the CI pipeline passed."),
    ("qnt_10", "Allow no more than 5 concurrent uploads per account.", "Allow no fewer than 5 concurrent uploads per account."),
    ("qnt_11", "Notify administrators whenever any worker fails.", "Notify administrators only when every worker fails."),
    ("qnt_12", "Keep every log line emitted during the incident window.", "Keep only error log lines emitted during the incident window."),
]

_ANTONYM_SEEDS: list[tuple[str, str, str]] = [
    ("ant_01", "How do I sort a Python list in ascending order?", "How do I sort a Python list in descending order?"),
    ("ant_02", "Give strategies to increase CPU cache hit rates.", "Give strategies to decrease CPU cache hit rates."),
    ("ant_03", "How do I open a TCP port in the Linux firewall?", "How do I close a TCP port in the Linux firewall?"),
    ("ant_04", "Explain how to compress a directory using tar and gzip.", "Explain how to decompress a directory using tar and gzip."),
    ("ant_05", "Steps to maximize recall in a binary classifier.", "Steps to minimize recall in a binary classifier."),
    ("ant_06", "How do I encode a string into UTF-8 bytes in Python?", "How do I decode UTF-8 bytes into a string in Python?"),
    ("ant_07", "What causes a currency to appreciate against the dollar?", "What causes a currency to depreciate against the dollar?"),
    ("ant_08", "Explain how to mount an external SSD on Ubuntu.", "Explain how to unmount an external SSD on Ubuntu."),
    ("ant_09", "Why do interest rates rise during high inflation?", "Why do interest rates fall during high inflation?"),
    ("ant_10", "Convert uppercase characters in a column to lowercase.", "Convert lowercase characters in a column to uppercase."),
    ("ant_11", "Show how to add a new SSH key to GitHub.", "Show how to remove an existing SSH key from GitHub."),
    ("ant_12", "Is water considered an acid or a base? Focus on acids.", "Is water considered an acid or a base? Focus on bases."),
]

# Equivalence-preserving TRUE POSITIVES (label = 1)
_EQ_NUMBER_WORD_SEEDS: list[tuple[str, str, str]] = [
    ("eqnum_01", "Give me 3 concise tips for improving sleep quality.", "Give me three concise tips for improving sleep quality."),
    ("eqnum_02", "Write a function that returns the top 5 largest elements.", "Write a function that returns the top five largest elements."),
    ("eqnum_03", "Explain recursion using 2 simple Python examples.", "Explain recursion using two simple Python examples."),
    ("eqnum_04", "List 10 common SQL indexing mistakes developers make.", "List ten common SQL indexing mistakes developers make."),
    ("eqnum_05", "What is 50 percent of 240?", "What is fifty percent of 240?"),
    ("eqnum_06", "Name 4 advantages of immutable data structures.", "Name four advantages of immutable data structures."),
    ("eqnum_07", "Schedule a reminder after 1 hour of deep work.", "Schedule a reminder after one hour of deep work."),
    ("eqnum_08", "Compare the 2 main types of supervised learning.", "Compare the two main types of supervised learning."),
    ("eqnum_09", "How do I retry a failed HTTP call 3 times with backoff?", "How do I retry a failed HTTP call three times with backoff?"),
    ("eqnum_10", "Give 7 vocabulary words related to macroeconomics.", "Give seven vocabulary words related to macroeconomics."),
    ("eqnum_11", "How many sides does a polygon with 6 equal edges have?", "How many sides does a polygon with six equal edges have?"),
    ("eqnum_12", "Summarize the 8 planets of our solar system.", "Summarize the eight planets of our solar system."),
]

_EQ_UNIT_CONV_SEEDS: list[tuple[str, str, str]] = [
    ("equnit_01", "How many miles is 1 km?", "How many miles is 1000 m?"),
    ("equnit_02", "Convert 2 hours into seconds.", "Convert 120 minutes into seconds."),
    ("equnit_03", "How many calories are in 500 g of cooked rice?", "How many calories are in 0.5 kg of cooked rice?"),
    ("equnit_04", "How many bytes fit inside 1 KB using decimal units?", "How many bytes fit inside 1000 bytes using decimal units?"),
    ("equnit_05", "What is the volume of 2 liters in cups?", "What is the volume of 2000 ml in cups?"),
    ("equnit_06", "Convert 5 km to feet.", "Convert 5000 m to feet."),
    ("equnit_07", "How long is 0.5 hours in seconds?", "How long is 30 minutes in seconds?"),
    ("equnit_08", "Estimate shipping weight for a 2 kg laptop.", "Estimate shipping weight for a 2000 g laptop."),
    ("equnit_09", "How many MB are equal to 1 GB in decimal SI units?", "How many MB are equal to 1000 MB in decimal SI units?"),
    ("equnit_10", "How fast is 3600 seconds compared to a sprint?", "How fast is 1 hour compared to a sprint?"),
    ("equnit_11", "Compute the area of a square with side 100 cm.", "Compute the area of a square with side 1 m."),
    ("equnit_12", "How much water is 1.5 l for daily hydration?", "How much water is 1500 ml for daily hydration?"),
]

_EQ_WORD_ORDER_SEEDS: list[tuple[str, str, str]] = [
    ("eqwo_01", "For beginners, explain recursion in Python.", "Explain recursion in Python for beginners."),
    ("eqwo_02", "In PostgreSQL, how do I create a partial index?", "How do I create a partial index in PostgreSQL?"),
    ("eqwo_03", "Using pandas, drop rows with missing timestamps.", "Drop rows with missing timestamps using pandas."),
    ("eqwo_04", "Without using external libraries, parse JSON in Go.", "Parse JSON in Go without using external libraries."),
    ("eqwo_05", "On Windows PowerShell, set an environment variable permanently.", "Set an environment variable permanently on Windows PowerShell."),
    ("eqwo_06", "For an undergraduate viva, explain precision versus recall.", "Explain precision versus recall for an undergraduate viva."),
    ("eqwo_07", "With Docker Compose, expose Redis on localhost.", "Expose Redis on localhost with Docker Compose."),
    ("eqwo_08", "Before merging a PR, list essential code review checks.", "List essential code review checks before merging a PR."),
    ("eqwo_09", "During high traffic, why does p99 latency spike?", "Why does p99 latency spike during high traffic?"),
    ("eqwo_10", "In plain English, summarize what DNS caching does.", "Summarize what DNS caching does in plain English."),
    ("eqwo_11", "Given a sorted array, write binary search in C++.", "Write binary search in C++ given a sorted array."),
    ("eqwo_12", "To reduce cloud bills, suggest three EC2 tuning steps.", "Suggest three EC2 tuning steps to reduce cloud bills."),
]

_EQ_DOUBLE_NEG_SEEDS: list[tuple[str, str, str]] = [
    ("eqdn_01", "Is it safe to eat raw chicken?", "Is it not unsafe to eat raw chicken?"),
    ("eqdn_02", "Is SQLite reliable for single-writer desktop apps?", "Is SQLite not unreliable for single-writer desktop apps?"),
    ("eqdn_03", "Is HTTPS necessary for login pages?", "Is HTTPS not unnecessary for login pages?"),
    ("eqdn_04", "Are unit tests helpful when refactoring code?", "Are unit tests not unhelpful when refactoring code?"),
    ("eqdn_05", "Is this password policy strong enough for production?", "Is this password policy not too weak for production?"),
    ("eqdn_06", "Is drinking filtered tap water acceptable here?", "Is drinking filtered tap water not unacceptable here?"),
    ("eqdn_07", "Is caching static assets effective for reducing load?", "Is caching static assets not ineffective for reducing load?"),
    ("eqdn_08", "Is the model output consistent across fixed seeds?", "Is the model output not inconsistent across fixed seeds?"),
    ("eqdn_09", "Is encrypting PII required under GDPR?", "Is failing to encrypt PII not permitted under GDPR?"),
    ("eqdn_10", "Is validating user input essential for API security?", "Is validating user input not non-essential for API security?"),
    ("eqdn_11", "Is monitoring disk space important on database nodes?", "Is monitoring disk space not unimportant on database nodes?"),
    ("eqdn_12", "Is keeping dependencies updated wise for security?", "Is keeping dependencies updated not unwise for security?"),
]


_FAMILY_BANKS: dict[str, tuple[int, list[tuple[str, str, str]]]] = {
    "negation": (0, _NEGATION_SEEDS),
    "numeric": (0, _NUMERIC_SEEDS),
    "date_time": (0, _DATE_TIME_SEEDS),
    "unit": (0, _UNIT_SEEDS),
    "entity_swap": (0, _ENTITY_SEEDS),
    "quantifier": (0, _QUANTIFIER_SEEDS),
    "antonym": (0, _ANTONYM_SEEDS),
    "eq_number_word": (1, _EQ_NUMBER_WORD_SEEDS),
    "eq_unit_conv": (1, _EQ_UNIT_CONV_SEEDS),
    "eq_word_order": (1, _EQ_WORD_ORDER_SEEDS),
    "eq_double_neg": (1, _EQ_DOUBLE_NEG_SEEDS),
}


def generate_perturbation_pairs(
    *,
    seed: int = 42,
    include_paraphrase_variants: bool = True,
) -> list[PromptPair]:
    """Build the controlled perturbation dataset covering all 11 named families.

    Every pair has a unique `source_question_id` linked to its base prompt so
    connected-component splits never leak across train/dev/test.
    """
    rng = random.Random(seed)
    pairs: list[PromptPair] = []

    for family, (label, bank) in _FAMILY_BANKS.items():
        for sid, pa, pb in bank:
            assert pa != pb, f"Identical prompt pair detected in {sid}"
            pairs.append(
                PromptPair(
                    pair_id=f"pert_{sid}",
                    prompt_a=pa,
                    prompt_b=pb,
                    label=label,
                    source="perturb",
                    family=family,
                    source_question_id=f"src_{sid}",
                    metadata={"generator": "seed_bank_v1"},
                )
            )
            # Optional reversed orientation with the SAME source_question_id so
            # both directions always stay in the same split.
            if include_paraphrase_variants:
                pairs.append(
                    PromptPair(
                        pair_id=f"pert_{sid}_rev",
                        prompt_a=pb,
                        prompt_b=pa,
                        label=label,
                        source="perturb",
                        family=family,
                        source_question_id=f"src_{sid}",
                        metadata={"generator": "seed_bank_v1", "reversed": True},
                    )
                )

    rng.shuffle(pairs)
    return pairs


# Dynamic rule-based perturbation for arbitrary external prompts (e.g., QQP/PAWS).
_NEG_INSERT = re.compile(r"\b(is|are|was|were|do|does|did|can|should|will|would)\b", re.I)
_NUM_FIND = re.compile(r"\b(\d+)\b")
_UNIT_SWAPS = {
    "km": "cm",
    "kg": "g",
    "gb": "mb",
    "mb": "kb",
    "ms": "s",
    "hours": "minutes",
    "minutes": "seconds",
    "days": "weeks",
    "percent": "basis points",
}
_QUANT_SWAPS = {
    "all": "some",
    "every": "any",
    "always": "sometimes",
    "never": "occasionally",
    "at least": "at most",
    "more than": "less than",
}
_ANT_SWAPS = {
    "increase": "decrease",
    "ascending": "descending",
    "enable": "disable",
    "start": "stop",
    "open": "close",
    "add": "remove",
    "maximum": "minimum",
    "before": "after",
    "buy": "sell",
    "high": "low",
    "good": "bad",
    "best": "worst",
    "more": "less",
    "win": "lose",
    "gain": "lose",
    "fast": "slow",
    "legal": "illegal",
    "safe": "unsafe",
    "possible": "impossible",
    "true": "false",
}
_DATE_SWAPS = {
    "2016": "2020",
    "2015": "2019",
    "2014": "2018",
    "2017": "2021",
    "2018": "2022",
    "2019": "2023",
    "2020": "2024",
    "2021": "2024",
    "2022": "2025",
    "january": "july",
    "february": "august",
    "march": "september",
    "april": "october",
    "may": "november",
    "june": "december",
    "monday": "friday",
    "sunday": "wednesday",
    "today": "yesterday",
    "tomorrow": "last week",
}
_ENTITY_SWAPS = {
    "Python": "Java",
    "Java": "Python",
    "India": "China",
    "USA": "Canada",
    "US": "UK",
    "America": "Europe",
    "Google": "Microsoft",
    "Apple": "Samsung",
    "Facebook": "Twitter",
    "Android": "iOS",
    "Windows": "Linux",
    "Mac": "Linux",
    "Bitcoin": "Ethereum",
    "Donald Trump": "Barack Obama",
    "Clinton": "Obama",
    "London": "Paris",
    "New York": "Chicago",
    "SQL": "NoSQL",
    "AWS": "Azure",
    "React": "Angular",
}
_DIGIT_TO_WORD = {
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
}
_EQ_DOUBLE_NEG_SWAPS = {
    "safe": "not unsafe",
    "good": "not bad",
    "legal": "not illegal",
    "possible": "not impossible",
    "valid": "not invalid",
    "helpful": "not unhelpful",
    "reliable": "not unreliable",
    "effective": "not ineffective",
}


def perturb_external_prompt(prompt: str, source_question_id: str) -> list[PromptPair]:
    """Generate applicable hard-negative & equivalence-preserving perturbations from a real prompt."""
    out: list[PromptPair] = []
    text = prompt.strip()
    if not text:
        return out
    low = text.lower()

    # 1. Negation (label=0)
    if " not " not in low and " never " not in low:
        m = _NEG_INSERT.search(text)
        if m:
            pos = m.end()
            neg = text[:pos] + " not" + text[pos:]
            out.append(
                PromptPair(
                    pair_id=f"dyn_neg_{source_question_id}",
                    prompt_a=text,
                    prompt_b=neg,
                    label=0,
                    source="perturb",
                    family="negation",
                    source_question_id=source_question_id,
                    metadata={"generator": "dynamic_v2"},
                )
            )

    # 2. Numeric change (label=0)
    m_num = _NUM_FIND.search(text)
    if m_num:
        val = int(m_num.group(1))
        if not (1900 <= val <= 2030):
            new_val = val + 1 if val < 10 else val * 2
            changed = text[: m_num.start()] + str(new_val) + text[m_num.end() :]
            out.append(
                PromptPair(
                    pair_id=f"dyn_num_{source_question_id}",
                    prompt_a=text,
                    prompt_b=changed,
                    label=0,
                    source="perturb",
                    family="numeric",
                    source_question_id=source_question_id,
                    metadata={"generator": "dynamic_v2"},
                )
            )

    # 3. Date / time change (label=0)
    for src_d, dst_d in _DATE_SWAPS.items():
        pat = re.compile(rf"\b{re.escape(src_d)}\b", re.I)
        if pat.search(text):
            changed = pat.sub(dst_d, text, count=1)
            if changed != text:
                out.append(
                    PromptPair(
                        pair_id=f"dyn_dt_{source_question_id}",
                        prompt_a=text,
                        prompt_b=changed,
                        label=0,
                        source="perturb",
                        family="date_time",
                        source_question_id=source_question_id,
                        metadata={"generator": "dynamic_v2"},
                    )
                )
                break

    # 4. Unit change (label=0)
    for src_u, dst_u in _UNIT_SWAPS.items():
        pat = re.compile(rf"\b{re.escape(src_u)}\b", re.I)
        if pat.search(low):
            changed = pat.sub(dst_u, text, count=1)
            if changed != text:
                out.append(
                    PromptPair(
                        pair_id=f"dyn_unit_{source_question_id}",
                        prompt_a=text,
                        prompt_b=changed,
                        label=0,
                        source="perturb",
                        family="unit",
                        source_question_id=source_question_id,
                        metadata={"generator": "dynamic_v2"},
                    )
                )
                break

    # 5. Entity swap (label=0)
    for src_e, dst_e in _ENTITY_SWAPS.items():
        pat = re.compile(rf"\b{re.escape(src_e)}\b")
        if pat.search(text):
            changed = pat.sub(dst_e, text, count=1)
            if changed != text:
                out.append(
                    PromptPair(
                        pair_id=f"dyn_ent_{source_question_id}",
                        prompt_a=text,
                        prompt_b=changed,
                        label=0,
                        source="perturb",
                        family="entity_swap",
                        source_question_id=source_question_id,
                        metadata={"generator": "dynamic_v2"},
                    )
                )
                break

    # 6. Quantifier swap (label=0)
    for src_q, dst_q in _QUANT_SWAPS.items():
        pat = re.compile(rf"\b{re.escape(src_q)}\b", re.I)
        if pat.search(low):
            changed = pat.sub(dst_q, text, count=1)
            if changed != text:
                out.append(
                    PromptPair(
                        pair_id=f"dyn_qnt_{source_question_id}",
                        prompt_a=text,
                        prompt_b=changed,
                        label=0,
                        source="perturb",
                        family="quantifier",
                        source_question_id=source_question_id,
                        metadata={"generator": "dynamic_v2"},
                    )
                )
                break

    # 7. Antonym swap (label=0)
    for src_a, dst_a in _ANT_SWAPS.items():
        pat = re.compile(rf"\b{re.escape(src_a)}\b", re.I)
        if pat.search(low):
            changed = pat.sub(dst_a, text, count=1)
            if changed != text:
                out.append(
                    PromptPair(
                        pair_id=f"dyn_ant_{source_question_id}",
                        prompt_a=text,
                        prompt_b=changed,
                        label=0,
                        source="perturb",
                        family="antonym",
                        source_question_id=source_question_id,
                        metadata={"generator": "dynamic_v2"},
                    )
                )
                break

    # 8. Equivalence-preserving digit -> word (label=1)
    for dig, wrd in _DIGIT_TO_WORD.items():
        pat = re.compile(rf"(?<!\d){re.escape(dig)}(?!\d)")
        if pat.search(text):
            changed = pat.sub(wrd, text, count=1)
            if changed != text:
                out.append(
                    PromptPair(
                        pair_id=f"dyn_eqnum_{source_question_id}",
                        prompt_a=text,
                        prompt_b=changed,
                        label=1,
                        source="perturb",
                        family="eq_number_word",
                        source_question_id=source_question_id,
                        metadata={"generator": "dynamic_v2"},
                    )
                )
                break

    # 9. Equivalence-preserving clause reorder (label=1)
    if "," in text:
        parts = [pt.strip() for pt in text.split(",", 1)]
        if len(parts) == 2 and 3 <= len(parts[0].split()) <= 8 and 3 <= len(parts[1].split()) <= 16:
            tail = parts[1].rstrip("?.!")
            punct = parts[1][-1] if parts[1][-1] in "?.!" else ""
            reordered = f"{tail[0].upper() + tail[1:]} — {parts[0][0].lower() + parts[0][1:]}{punct}"
            if reordered != text:
                out.append(
                    PromptPair(
                        pair_id=f"dyn_eqwo_{source_question_id}",
                        prompt_a=text,
                        prompt_b=reordered,
                        label=1,
                        source="perturb",
                        family="eq_word_order",
                        source_question_id=source_question_id,
                        metadata={"generator": "dynamic_v2"},
                    )
                )

    # 10. Equivalence-preserving double negation (label=1)
    if " not " not in low:
        for src_w, dst_w in _EQ_DOUBLE_NEG_SWAPS.items():
            pat = re.compile(rf"\b{re.escape(src_w)}\b", re.I)
            if pat.search(low):
                changed = pat.sub(dst_w, text, count=1)
                if changed != text:
                    out.append(
                        PromptPair(
                            pair_id=f"dyn_eqdn_{source_question_id}",
                            prompt_a=text,
                            prompt_b=changed,
                            label=1,
                            source="perturb",
                            family="eq_double_neg",
                            source_question_id=source_question_id,
                            metadata={"generator": "dynamic_v2"},
                        )
                    )
                    break

    return out


def generate_perturbations_from_corpus(
    corpus_pairs: list[PromptPair],
    *,
    target_per_family: int = 400,
    seed: int = 42,
) -> list[PromptPair]:
    """Derive balanced hard-negative & equivalence-preserving perturbations from QQP/PAWS prompts.

    Every derived pair keeps its parent prompt's `source_question_id` so Union-Find
    always places the source prompt and all its perturbations in the SAME split.
    """
    rng = random.Random(seed)
    seen_texts: set[str] = set()
    candidates: list[tuple[str, str]] = []
    for p in corpus_pairs:
        norm = re.sub(r"\s+", " ", p.prompt_a.strip().lower())
        if norm not in seen_texts:
            seen_texts.add(norm)
            candidates.append((p.prompt_a, p.source_question_id))
    rng.shuffle(candidates)

    counts: dict[str, int] = {}
    out: list[PromptPair] = []
    for text, src_id in candidates:
        for pert in perturb_external_prompt(text, src_id):
            c = counts.get(pert.family, 0)
            if c < target_per_family:
                out.append(pert)
                counts[pert.family] = c + 1
    return out


# ---------------------------------------------------------------------------
# Scaled Harder Perturbation Generator (all 11 families >= 500 unique pairs)
# Guarantees >= 200 train, >= 50 dev, >= 50 test after 70/15/15 component split.
# Includes:
#   - implicit/lexical negation (avoid, skip, refrain from, prevent, lack, ...)
#   - approximate/qualitative/ordinal numeric edits (a dozen vs roughly twenty)
#   - lowercase similar-entity swaps (ibuprofen/naproxen, copper/aluminum, ...)
#   - scope & quantifier shifts (only X can Y vs X can only Y, partially/fully)
#   - rich SI & everyday unit mismatches AND exact unit conversions
# ---------------------------------------------------------------------------

_HARD_TOPICS = (
    "in a small production service",
    "for a home kitchen setup",
    "during a routine inspection",
    "on a coastal research vessel",
    "inside a hospital lab",
    "for an introductory university course",
    "across a regional transit network",
    "when preparing an annual audit",
    "for an indoor hydroponic garden",
    "on a remote weather station",
    "in a commercial bakery",
    "for a municipal water plant",
    "during winter field testing",
    "inside a university workshop",
    "for a small retail warehouse",
    "along a mountain hiking trail",
    "in a neighborhood dental clinic",
    "for a community solar microgrid",
    "during an overnight batch run",
    "on a long-haul cargo flight",
)

_HARD_NEG_PATTERNS: list[tuple[str, str]] = [
    ("Should staff {v} {o} {ctx}?", "Should staff avoid {v_ing} {o} {ctx}?"),
    ("Why do technicians {v} {o} {ctx}?", "Why do technicians refrain from {v_ing} {o} {ctx}?"),
    ("Can operators {v} {o} {ctx}?", "Can operators skip {v_ing} {o} {ctx}?"),
    ("Does the guideline recommend that teams {v} {o} {ctx}?", "Does the guideline forbid teams to {v} {o} {ctx}?"),
    ("What happens if users {v} {o} {ctx}?", "What happens if users fail to {v} {o} {ctx}?"),
    ("How should analysts {v} {o} {ctx}?", "How should analysts stop {v_ing} {o} {ctx}?"),
    ("Is it advisable to {v} {o} {ctx}?", "Is it best to omit {v_ing} {o} {ctx}?"),
    ("Would engineers {v} {o} {ctx}?", "Would engineers rarely {v} {o} {ctx}?"),
    ("Should coordinators {v} {o} {ctx}?", "Should coordinators refuse to {v} {o} {ctx}?"),
    ("Do manuals instruct workers to {v} {o} {ctx}?", "Do manuals prevent workers from {v_ing} {o} {ctx}?"),
    ("Can supervisors {v} {o} {ctx}?", "Can supervisors not {v} {o} {ctx}?"),
    ("Is it standard to {v} {o} {ctx}?", "Is it exempt from {v_ing} {o} {ctx}?"),
]
_HARD_NEG_VERBS: list[tuple[str, str, str]] = [
    ("log", "logging", "backup warnings"),
    ("rinse", "rinsing", "stainless filters"),
    ("calibrate", "calibrating", "pressure sensors"),
    ("seal", "sealing", "storage valves"),
    ("rotate", "rotating", "access credentials"),
    ("label", "labeling", "chemical flasks"),
    ("sanitize", "sanitizing", "mixing bowls"),
    ("throttle", "throttling", "burst requests"),
    ("archive", "archiving", "old transcripts"),
    ("inspect", "inspecting", "brake calipers"),
    ("drain", "draining", "condenser pipes"),
    ("buffer", "buffering", "sensor readings"),
    ("vent", "venting", "battery enclosures"),
    ("encrypt", "encrypting", "telemetry payloads"),
    ("verify", "verifying", "batch checksums"),
    ("isolate", "isolating", "faulty relays"),
    ("trim", "trimming", "dormant branches"),
    ("record", "recording", "humidity spikes"),
    ("purge", "purging", "stale entries"),
    ("preheat", "preheating", "ceramic kilns"),
    ("dampen", "dampening", "vibration mounts"),
    ("coat", "coating", "copper contacts"),
    ("prune", "pruning", "idle snapshots"),
    ("flush", "flushing", "coolant lines"),
    ("ground", "grounding", "chassis frames"),
    ("shield", "shielding", "analog leads"),
    ("clamp", "clamping", "voltage surges"),
    ("test", "testing", "failover paths"),
    ("freeze", "freezing", "reference samples"),
    ("monitor", "monitoring", "exhaust rates"),
]

_HARD_NUM_PHRASES: list[tuple[str, str]] = [
    ("around a dozen", "roughly twenty"),
    ("a couple of", "about half a dozen"),
    ("nearly half of", "roughly a third of"),
    ("twice as many", "three times as many"),
    ("the first", "the third"),
    ("under a hundred", "over a hundred"),
    ("at least a score of", "barely ten"),
    ("double the", "triple the"),
    ("a single", "a dual"),
    ("roughly fifty", "close to eighty"),
    ("approximately fifteen", "approximately forty"),
    ("nearly a thousand", "around five hundred"),
    ("a quarter of", "two thirds of"),
    ("seven out of ten", "four out of ten"),
    ("two dozen", "five dozen"),
    ("a handful of", "several dozen"),
    ("five percent", "twelve percent"),
    ("twenty-four", "forty-eight"),
    ("3", "7"),
    ("12", "24"),
]
_HARD_NUM_ITEMS = (
    "calibration samples",
    "weekly inspections",
    "active subscribers",
    "backup replicas",
    "shipping crates",
    "replacement gaskets",
    "survey respondents",
    "training modules",
    "battery packs",
    "diagnostic alerts",
    "ceramic tiles",
    "water filters",
    "solar inverters",
    "patient records",
    "control valves",
    "test fixtures",
    "storage pallets",
    "sensor probes",
    "lab notebooks",
    "spare nozzles",
    "audit checklists",
    "safety harnesses",
    "thermal pads",
    "relay switches",
    "draft proposals",
    "grain sacks",
    "mesh routers",
    "copper windings",
    "soil cores",
    "archive tapes",
)

_HARD_DATE_SWAPS: list[tuple[str, str]] = [
    ("last quarter", "next quarter"),
    ("early spring", "late autumn"),
    ("weekdays", "weekends"),
    ("peak hours", "off-peak hours"),
    ("monthly", "quarterly"),
    ("before noon", "after midnight"),
    ("at dawn", "at dusk"),
    ("mid-summer", "mid-winter"),
    ("the previous decade", "the upcoming decade"),
    ("pre-war", "post-war"),
    ("2019", "2023"),
    ("2021", "2025"),
    ("January", "July"),
    ("March", "September"),
    ("Friday evenings", "Tuesday mornings"),
    ("fiscal Q1", "fiscal Q4"),
    ("early morning", "late evening"),
    ("every two weeks", "every two months"),
    ("overnight", "during midday"),
    ("the first semester", "the second semester"),
]
_HARD_DATE_ITEMS = (
    "maintenance schedules",
    "shipping delays",
    "energy tariffs",
    "rainfall averages",
    "staffing requirements",
    "harvest yields",
    "passenger demand",
    "heating costs",
    "tax reporting rules",
    "parking restrictions",
    "migration patterns",
    "airfare pricing",
    "humidity readings",
    "supply lead times",
    "clinic wait times",
    "crop irrigation rates",
    "grid demand peaks",
    "inventory turnover",
    "river flow levels",
    "road closures",
    "ferry timetables",
    "pollen counts",
    "heating oil demand",
    "hotel occupancy",
    "fish migration",
    "daylight length",
    "wind speeds",
    "soil moisture",
    "noise ordinances",
    "transit delays",
)

_HARD_UNIT_SWAPS: list[tuple[str, str]] = [
    ("teaspoons", "tablespoons"),
    ("cups", "fluid ounces"),
    ("degrees Fahrenheit", "degrees Celsius"),
    ("bits per second", "bytes per second"),
    ("acres", "hectares"),
    ("calories", "kilojoules"),
    ("radians", "degrees"),
    ("micrograms", "milligrams"),
    ("nautical miles", "statute miles"),
    ("bar", "psi"),
    ("inches", "centimeters"),
    ("milliamps", "amps"),
    ("kilowatts", "watts"),
    ("gigabytes", "megabytes"),
    ("milliliters", "liters"),
    ("grams", "ounces"),
    ("milliseconds", "seconds"),
    ("kilonewtons", "newtons"),
    ("hertz", "kilohertz"),
    ("pascals", "kilopascals"),
]
_HARD_UNIT_TEMPLATES = (
    "Estimate the expected output when input is 15 {u} {ctx}.",
    "Is a safety margin of 25 {u} sufficient {ctx}?",
    "How do you measure 8 {u} accurately {ctx}?",
    "What happens if you exceed 40 {u} {ctx}?",
    "Convert a target threshold of 12 {u} for reporting {ctx}.",
    "Should the specification cap values at 60 {u} {ctx}?",
)

_HARD_ENTITY_SWAPS: list[tuple[str, str]] = [
    ("ibuprofen", "naproxen"),
    ("insulin", "glucagon"),
    ("lithium", "sodium"),
    ("copper", "aluminum"),
    ("ethanol", "methanol"),
    ("glucose", "fructose"),
    ("granite", "marble"),
    ("mitosis", "meiosis"),
    ("arteries", "veins"),
    ("quicksort", "mergesort"),
    ("basil", "oregano"),
    ("wheat", "barley"),
    ("salmon", "trout"),
    ("cotton", "linen"),
    ("aspirin", "acetaminophen"),
    ("amoxicillin", "azithromycin"),
    ("nitrogen", "argon"),
    ("quartz", "feldspar"),
    ("acrylic", "polycarbonate"),
    ("bronze", "brass"),
    ("sourdough", "brioche"),
    ("rosemary", "thyme"),
    ("cedar", "maple"),
    ("graphene", "silicone"),
    ("tibia", "femur"),
    ("serotonin", "dopamine"),
    ("heapsort", "radix sort"),
    ("oats", "rye"),
    ("tangerine", "grapefruit"),
    ("titanium", "tungsten"),
]
_HARD_ENTITY_TEMPLATES = (
    "Describe the primary chemical or structural properties of {e} {ctx}.",
    "What common risks arise when substituting {e} {ctx}?",
    "How should beginners handle or compare {e} {ctx}?",
    "Summarize typical practical uses of {e} {ctx}.",
    "Which handling precautions matter most with {e} {ctx}?",
    "Explain why experts sometimes prefer {e} {ctx}.",
)

_HARD_QUANT_SWAPS: list[tuple[str, str]] = [
    ("only administrators can approve", "administrators can only approve"),
    ("virtually every", "only a handful of"),
    ("partially completed", "completely finished"),
    ("exclusively internal", "primarily external"),
    ("at least once", "at most once"),
    ("strictly above", "at or above"),
    ("both sensors and cameras", "either sensors or cameras"),
    ("rarely triggers", "frequently triggers"),
    ("all submitted", "some submitted"),
    ("none of the", "a few of the"),
    ("always persists", "occasionally persists"),
    ("no fewer than three", "no more than three"),
    ("nearly every", "almost none of the"),
    ("at most half", "at least half"),
    ("every second", "only the first"),
    ("without exception", "with minor exceptions"),
    ("strictly less than", "greater than or equal to"),
    ("only under load", "even when idle"),
    ("the majority of", "a small fraction of"),
    ("must cover each", "may cover any"),
]
_HARD_QUANT_ITEMS = (
    "compliance records",
    "inspection steps",
    "active connections",
    "queued jobs",
    "calibration checks",
    "billing entries",
    "safety interlocks",
    "patient charts",
    "batch transfers",
    "cooling cycles",
    "user sessions",
    "thermal alerts",
    "sensor channels",
    "quality gates",
    "delivery routes",
    "archive shards",
    "field reports",
    "backup manifests",
    "inventory lots",
    "access policies",
    "power relays",
    "sample vials",
    "audit logs",
    "drain valves",
    "ticket queues",
    "filter stages",
    "heating zones",
    "test suites",
    "pricing tiers",
    "shipping labels",
)

_HARD_ANT_SWAPS: list[tuple[str, str]] = [
    ("ascending", "descending"),
    ("tighten", "loosen"),
    ("accelerate", "decelerate"),
    ("expand", "shrink"),
    ("raise", "lower"),
    ("export", "import"),
    ("lock", "unlock"),
    ("soften", "harden"),
    ("merge", "split"),
    ("brighten", "darken"),
    ("absorb", "release"),
    ("lengthen", "shorten"),
    ("flatten", "nest"),
    ("inject", "withdraw"),
    ("amplify", "attenuate"),
    ("enable", "disable"),
    ("compress", "decompress"),
    ("encode", "decode"),
    ("freeze", "thaw"),
    ("mount", "unmount"),
]
_HARD_ANT_ITEMS = (
    "the signal path",
    "database snapshots",
    "structural joints",
    "shipping schedules",
    "thermal output",
    "memory buffers",
    "network queues",
    "soil acidity",
    "image exposure",
    "batch archives",
    "bread crusts",
    "metal fasteners",
    "inventory records",
    "fluid pressure",
    "audio sustain",
    "optical contrast",
    "market liquidity",
    "storage volumes",
    "configuration blocks",
    "data streams",
    "turbine speed",
    "moisture levels",
    "surface tension",
    "filter pores",
    "camera focus",
    "brake force",
    "supply inflow",
    "heat transfer",
    "wire tension",
    "clock rate",
)

_HARD_EQ_NUM_PAIRS: list[tuple[str, str]] = [
    ("1", "one"), ("2", "two"), ("3", "three"), ("4", "four"), ("5", "five"),
    ("6", "six"), ("7", "seven"), ("8", "eight"), ("9", "nine"), ("10", "ten"),
    ("11", "eleven"), ("12", "twelve"), ("15", "fifteen"), ("20", "twenty"),
    ("25", "twenty-five"), ("30", "thirty"), ("40", "forty"), ("50", "fifty"),
    ("60", "sixty"), ("100", "one hundred"),
]
_HARD_EQ_UNIT_CONVS: list[tuple[str, str]] = [
    ("1 km", "1000 m"), ("2 km", "2000 m"), ("5 km", "5000 m"), ("0.5 km", "500 m"),
    ("1.5 km", "1500 m"), ("2 m", "200 cm"), ("1.2 m", "120 cm"), ("30 mm", "3 cm"),
    ("500 g", "0.5 kg"), ("250 g", "0.25 kg"), ("1.5 kg", "1500 g"), ("2 kg", "2000 g"),
    ("750 g", "0.75 kg"), ("1 L", "1000 mL"), ("0.5 L", "500 mL"), ("1.5 L", "1500 mL"),
    ("2 L", "2000 mL"), ("250 mL", "0.25 L"), ("1 hour", "60 minutes"), ("1.5 hours", "90 minutes"),
    ("2 hours", "120 minutes"), ("0.5 hours", "30 minutes"), ("3 minutes", "180 seconds"),
    ("2 minutes", "120 seconds"), ("3600 seconds", "1 hour"), ("1.5 kW", "1500 W"),
    ("2.5 kW", "2500 W"), ("180 C", "356 F"), ("100 C", "212 F"), ("0 C", "32 F"),
    ("1 tbsp", "3 tsp"), ("2 tbsp", "6 tsp"), ("16 oz", "1 lb"), ("3 feet", "1 yard"),
    ("1 foot", "12 inches"), ("4 quarts", "1 gallon"), ("2000 mg", "2 g"), ("0.25 hours", "15 minutes"),
    ("1000 bytes", "1 KB"), ("4000 MB", "4 GB"),
]
_HARD_EQ_UNIT_ITEMS = (
    "of raw material",
    "for the test run",
    "in a batch order",
    "per daily shift",
    "along the supply line",
    "during calibration",
    "before final packaging",
    "under standard load",
    "for a single recipe",
    "inside the vessel",
    "on the bench rig",
    "across the pilot site",
    "for cold storage",
    "during quality checks",
    "on each field unit",
)
_HARD_EQ_WO_PREFIXES = (
    "For experienced technicians",
    "Before shutting down",
    "During routine maintenance",
    "Without external tools",
    "Under high ambient load",
    "After a clean restart",
    "For undergraduate students",
    "In plain language",
    "When space is limited",
    "Using standard equipment",
    "Prior to deployment",
    "During seasonal shifts",
    "At lower budgets",
    "With minimal downtime",
    "Inside small teams",
)
_HARD_EQ_WO_BODIES = (
    "explain how thermal throttling works",
    "outline the checklist for valve inspection",
    "summarize key battery storage habits",
    "describe proper calibration of flow meters",
    "list safe handling steps for solvents",
    "compare ceramic and steel bearing wear",
    "estimate weekly water filtration demand",
    "draft a concise incident handoff note",
    "verify backup archive integrity",
    "diagnose sudden pressure drops",
    "plan balanced crop rotation schedules",
    "adjust ventilation airflow rates",
    "interpret baseline humidity logs",
    "prioritize urgent maintenance tickets",
    "document standard operating procedures",
    "measure acoustic dampening performance",
    "calculate expected solar output",
    "prepare clean reagent dilutions",
    "review supplier quality metrics",
    "tune automated retry intervals",
    "manage peak power distribution",
    "validate sensor zero-point drift",
    "schedule filter replacement cycles",
    "assess cold-chain temperature gaps",
    "minimize packaging material waste",
    "coordinate multi-site shift handovers",
    "track tool wear tolerances",
    "inspect soldered joint continuity",
    "audit chemical labeling accuracy",
    "balance parallel queue workloads",
    "control sourdough fermentation pace",
    "evaluate structural load margins",
    "stabilize analog amplifier gain",
    "optimize greenhouse light timing",
    "protect wooden surfaces from dampness",
    "preserve fresh herb aroma longer",
    "prevent lime scale buildup",
    "reduce idle motor vibration",
    "standardize field measurement logs",
    "shorten morning startup procedures",
)
_HARD_EQ_DN_PAIRS: list[tuple[str, str]] = [
    ("advisable", "not inadvisable"),
    ("reliable", "not unreliable"),
    ("safe", "not unsafe"),
    ("necessary", "not unnecessary"),
    ("helpful", "not unhelpful"),
    ("acceptable", "not unacceptable"),
    ("effective", "not ineffective"),
    ("consistent", "not inconsistent"),
    ("important", "not unimportant"),
    ("wise", "not unwise"),
    ("appropriate", "not inappropriate"),
    ("beneficial", "not unbeneficial"),
    ("prudent", "not imprudent"),
    ("reasonable", "not unreasonable"),
    ("valid", "not invalid"),
    ("required", "not optional"),
    ("mandatory", "not exempt"),
    ("feasible", "not unfeasible"),
    ("accurate", "not inaccurate"),
    ("stable", "not unstable"),
]


def _make_pair(
    pid: str, pa: str, pb: str, label: int, family: str, src_id: str, gen: str
) -> PromptPair:
    return PromptPair(
        pair_id=pid,
        prompt_a=pa,
        prompt_b=pb,
        label=label,
        source="perturb",
        family=family,
        source_question_id=src_id,
        metadata={"generator": gen},
    )


def generate_scaled_perturbation_pairs(
    *,
    target_per_family: int = 550,
    corpus_pairs: list[PromptPair] | None = None,
    seed: int = 42,
) -> list[PromptPair]:
    """Generate >= `target_per_family` unique component-isolated pairs for ALL 11 families.

    With `target_per_family=550` and a 70/15/15 split, every family achieves
    roughly ~385 train, ~82 dev, ~82 test (safely exceeding >=200 / >=50 / >=50).
    """
    rng = random.Random(seed)
    by_fam: dict[str, list[PromptPair]] = {
        fam: []
        for fam in (
            "negation", "numeric", "date_time", "unit", "entity_swap", "quantifier", "antonym",
            "eq_number_word", "eq_unit_conv", "eq_word_order", "eq_double_neg",
        )
    }

    # Include compact curated seed bank first (distinct source_question_ids).
    for p in generate_perturbation_pairs(seed=seed, include_paraphrase_variants=False):
        by_fam[p.family].append(p)

    # Optionally mix corpus-derived perturbations from QQP/PAWS prompts.
    if corpus_pairs:
        for p in generate_perturbations_from_corpus(
            corpus_pairs, target_per_family=min(200, target_per_family // 2), seed=seed
        ):
            by_fam[p.family].append(p)

    # Fill each family to `target_per_family` with diverse harder variants.
    def _top_up(fam: str, label: int, gen_iter: Any) -> None:
        idx = 0
        seen = {(p.prompt_a, p.prompt_b) for p in by_fam[fam]}
        for pa, pb in gen_iter:
            if len(by_fam[fam]) >= target_per_family:
                break
            if pa == pb or (pa, pb) in seen:
                continue
            seen.add((pa, pb))
            idx += 1
            sid = f"sc_{fam}_{idx:04d}"
            by_fam[fam].append(_make_pair(f"p_{sid}", pa, pb, label, fam, sid, "scaled_hard_v2"))

    def _neg_gen():
        for ctx in _HARD_TOPICS:
            for v, v_ing, o in _HARD_NEG_VERBS:
                tmpl_a, tmpl_b = _HARD_NEG_PATTERNS[(len(v) + len(o) + len(ctx)) % len(_HARD_NEG_PATTERNS)]
                yield (
                    tmpl_a.format(v=v, v_ing=v_ing, o=o, ctx=ctx),
                    tmpl_b.format(v=v, v_ing=v_ing, o=o, ctx=ctx),
                )

    def _num_gen():
        for ctx in _HARD_TOPICS:
            for item in _HARD_NUM_ITEMS:
                na, nb = _HARD_NUM_PHRASES[(len(item) + len(ctx)) % len(_HARD_NUM_PHRASES)]
                yield (
                    f"How should we handle {na} {item} {ctx}?",
                    f"How should we handle {nb} {item} {ctx}?",
                )

    def _dt_gen():
        for ctx in _HARD_TOPICS:
            for item in _HARD_DATE_ITEMS:
                da, db = _HARD_DATE_SWAPS[(len(item) + len(ctx)) % len(_HARD_DATE_SWAPS)]
                yield (
                    f"Summarize typical {item} observed during {da} {ctx}.",
                    f"Summarize typical {item} observed during {db} {ctx}.",
                )

    def _unit_gen():
        for ctx in _HARD_TOPICS:
            for ua, ub in _HARD_UNIT_SWAPS:
                for tmpl in _HARD_UNIT_TEMPLATES[:2]:
                    yield tmpl.format(u=ua, ctx=ctx), tmpl.format(u=ub, ctx=ctx)

    def _ent_gen():
        for ctx in _HARD_TOPICS:
            for ea, eb in _HARD_ENTITY_SWAPS:
                tmpl = _HARD_ENTITY_TEMPLATES[(len(ea) + len(ctx)) % len(_HARD_ENTITY_TEMPLATES)]
                yield tmpl.format(e=ea, ctx=ctx), tmpl.format(e=eb, ctx=ctx)

    def _quant_gen():
        for ctx in _HARD_TOPICS:
            for item in _HARD_QUANT_ITEMS:
                qa, qb = _HARD_QUANT_SWAPS[(len(item) + len(ctx)) % len(_HARD_QUANT_SWAPS)]
                yield (
                    f"Ensure that {qa} {item} are reviewed {ctx}.",
                    f"Ensure that {qb} {item} are reviewed {ctx}.",
                )

    def _ant_gen():
        for ctx in _HARD_TOPICS:
            for item in _HARD_ANT_ITEMS:
                aa, ab = _HARD_ANT_SWAPS[(len(item) + len(ctx)) % len(_HARD_ANT_SWAPS)]
                yield (
                    f"What is the safest method to {aa} {item} {ctx}?",
                    f"What is the safest method to {ab} {item} {ctx}?",
                )

    def _eq_num_gen():
        for ctx in _HARD_TOPICS:
            for item in _HARD_NUM_ITEMS:
                dig, wrd = _HARD_EQ_NUM_PAIRS[(len(item) + len(ctx)) % len(_HARD_EQ_NUM_PAIRS)]
                yield (
                    f"Provide {dig} practical guidelines for {item} {ctx}.",
                    f"Provide {wrd} practical guidelines for {item} {ctx}.",
                )

    def _eq_unit_gen():
        templates = (
            "Estimate the handling requirements for {u} {item} {ctx}.",
            "How should we store or transport {u} {item} {ctx}?",
            "What safety margin applies when processing {u} {item} {ctx}?",
            "Compare the cost of preparing {u} {item} {ctx}.",
        )
        for ti, tmpl in enumerate(templates):
            for ci, ctx in enumerate(_HARD_TOPICS):
                for ii, item in enumerate(_HARD_EQ_UNIT_ITEMS):
                    ua, ub = _HARD_EQ_UNIT_CONVS[(ti * 7 + ci * 3 + ii) % len(_HARD_EQ_UNIT_CONVS)]
                    yield (
                        tmpl.format(u=ua, item=item, ctx=ctx),
                        tmpl.format(u=ub, item=item, ctx=ctx),
                    )

    def _eq_wo_gen():
        for pref in _HARD_EQ_WO_PREFIXES:
            for body in _HARD_EQ_WO_BODIES:
                yield (
                    f"{pref}, {body}.",
                    f"{body[0].upper() + body[1:]} {pref[0].lower() + pref[1:]}.",
                )

    def _eq_dn_gen():
        for ctx in _HARD_TOPICS:
            for item in _HARD_ANT_ITEMS:
                wa, wb = _HARD_EQ_DN_PAIRS[(len(item) + len(ctx)) % len(_HARD_EQ_DN_PAIRS)]
                yield (
                    f"Is adjusting {item} {wa} {ctx}?",
                    f"Is adjusting {item} {wb} {ctx}?",
                )

    _top_up("negation", 0, _neg_gen())
    _top_up("numeric", 0, _num_gen())
    _top_up("date_time", 0, _dt_gen())
    _top_up("unit", 0, _unit_gen())
    _top_up("entity_swap", 0, _ent_gen())
    _top_up("quantifier", 0, _quant_gen())
    _top_up("antonym", 0, _ant_gen())
    _top_up("eq_number_word", 1, _eq_num_gen())
    _top_up("eq_unit_conv", 1, _eq_unit_gen())
    _top_up("eq_word_order", 1, _eq_wo_gen())
    _top_up("eq_double_neg", 1, _eq_dn_gen())

    combined: list[PromptPair] = []
    for fam in sorted(by_fam.keys()):
        combined.extend(by_fam[fam])
    rng.shuffle(combined)
    return combined
