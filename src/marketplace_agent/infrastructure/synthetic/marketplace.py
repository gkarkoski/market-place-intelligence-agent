"""Generate a repeatable Brazilian Portuguese marketplace without a model or API."""

from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import exp, log
from random import Random
from uuid import NAMESPACE_URL, uuid5

from marketplace_agent.application.seed_marketplace import EvaluationLabel, SeedBundle
from marketplace_agent.domain.marketplace import (
    HISTORY_DAYS, Category, Condition, Conversation, Dataset, DatasetIdentity, Listing, Message,
    MetricDay, ProductFamily, Seller,
)
from marketplace_agent.domain.metrics import utc_midnight
from marketplace_agent.infrastructure.synthetic.catalog import (
    BUYER_FOLLOW_UPS, BUYER_MESSAGES, CATALOG, DESCRIPTIONS, REGIONS, SELLER_MESSAGES,
    SHORT_DESCRIPTIONS, TITLES,
)

DEFAULT_SEED = 42
DEFAULT_REFERENCE_DATE = date(2026, 12, 1)
SYNTHETIC_BASELINE_FINGERPRINT = "4f0ffe6ca2133839cbfd254ad5d653744d916fe47e3c031fe76896672553fe9e"
GENERATOR_VERSION = 1
SCENARIO_COUNTS = {
    "healthy": 320, "overpriced": 150, "unanswered": 130, "incomplete": 100,
    "low_traffic": 85, "low_contact_rate": 65, "category_downturn": 60,
    "mixed": 45, "contradictory": 25, "insufficient_evidence": 20,
}
_FACTORS = {
    "healthy": (),
    "overpriced": ("Above-segment price", "Reduced contact propensity"),
    "unanswered": ("Reduced seller reply probability", "Longer seller reply delays"),
    "incomplete": ("Sparse or absent description", "Few listing photos"),
    "low_traffic": ("Reduced impressions",),
    "low_contact_rate": ("Reduced contact propensity without a specified root cause",),
    "category_downturn": ("Shared regional category demand decline in the final 21 days",),
    "mixed": ("Above-segment price", "Reduced contact propensity", "Longer seller reply delays"),
    "contradictory": ("Above-segment price", "Strong contact propensity"),
    "insufficient_evidence": ("Recently published offer", "Gaps in view coverage", "Small product cohort"),
}
_UNSUPPORTED = (
    "Observed associations establish that any single factor caused the outcome.",
    "A buyer contact proves a completed sale or an unobserved sale count is zero.",
)


@dataclass(frozen=True, slots=True)
class _OfferSlot:
    family: ProductFamily
    base_price_brl: int
    region: str
    condition: Condition
    scarce: bool = False


@dataclass(frozen=True, slots=True)
class _SellerSlot:
    seller: Seller
    recurring_reply_problem: bool


def _stable_id(seed: int, key: str) -> str:
    return uuid5(NAMESPACE_URL, f"marketplace-agent/v{GENERATOR_VERSION}/{seed}/{key}").hex


def _build_catalog(rng: Random) -> tuple[list[Category], list[ProductFamily], list[_OfferSlot]]:
    categories, families, slots = [], [], []
    for category_index, (category_id, name, count, products, rare) in enumerate(CATALOG):
        categories.append(Category(category_id, name))
        common = count - (5 if rare else 0)
        sizes = [common // len(products) + (i < common % len(products)) for i in range(len(products))]
        for index, ((product, base_price), size) in enumerate(zip(products, sizes, strict=True)):
            family = ProductFamily(f"{category_id}-{index + 1}", category_id, product)
            families.append(family)
            region = REGIONS[(category_index + index) % len(REGIONS)]
            secondary = REGIONS[(category_index + index + 1) % len(REGIONS)]
            # Keep both segments large enough to support a benchmark after self-exclusion.
            used_count = size - max(6, int(size * 0.25))
            slots.extend(_OfferSlot(family, base_price, region, "used") for _ in range(used_count))
            slots.extend(_OfferSlot(family, base_price, secondary, "new") for _ in range(size - used_count))
        if rare is not None:
            product, base_price = rare
            family = ProductFamily(f"{category_id}-4", category_id, product)
            families.append(family)
            slots.extend(_OfferSlot(family, base_price, REGIONS[category_index % len(REGIONS)], "used", True)
                         for _ in range(5))
    rng.shuffle(slots)
    return categories, families, slots


def _assign_scenarios(slots: list[_OfferSlot], rng: Random) -> list[str]:
    assigned = {index: "insufficient_evidence" for index, slot in enumerate(slots) if slot.scarce}
    for category, affected_region in (("home", "Curitiba (PR)"), ("sports", "Belo Horizonte (MG)")):
        affected = [i for i, slot in enumerate(slots) if not slot.scarce
                    and slot.family.category_id == category and slot.region == affected_region]
        assigned.update(dict.fromkeys(rng.sample(affected, 30), "category_downturn"))
    available = Counter(SCENARIO_COUNTS) - Counter(assigned.values())
    pool = list(available.elements())
    rng.shuffle(pool)
    scenarios = [assigned[index] if index in assigned else pool.pop() for index in range(len(slots))]
    if pool or Counter(scenarios) != SCENARIO_COUNTS:
        raise RuntimeError("Synthetic scenario allocation does not match the approved proportions.")
    return scenarios


def _assign_sellers(
    seed: int, first_day: date, scenarios: list[str], rng: Random,
) -> tuple[list[Seller], list[_SellerSlot]]:
    quotas = [1] * 125 + [3] * 75 + [10] * 40 + [25] * 10
    recurring = {*rng.sample(range(200, 240), 10), *rng.sample(range(240, 250), 2)}
    sellers = [Seller(_stable_id(seed, f"seller/{index}"),
                      utc_midnight(first_day - timedelta(days=rng.randint(14, 365))))
               for index in range(len(quotas))]
    troubled = [_SellerSlot(sellers[i], True) for i in sorted(recurring) for _ in range(quotas[i])]
    regular = [_SellerSlot(sellers[i], False) for i in range(len(quotas)) if i not in recurring
               for _ in range(quotas[i])]
    rng.shuffle(troubled)
    rng.shuffle(regular)
    concentrated = set(rng.sample([i for i, scenario in enumerate(scenarios) if scenario == "unanswered"], 100))
    healthy_count = SCENARIO_COUNTS["healthy"]
    healthy = regular[:healthy_count]
    reserved, remaining = troubled[:100], regular[healthy_count:] + troubled[100:]
    rng.shuffle(remaining)
    assigned = [healthy.pop() if scenario == "healthy" else reserved.pop() if i in concentrated else remaining.pop()
                for i, scenario in enumerate(scenarios)]
    return sellers, assigned


def _listing(
    seed: int, index: int, slot: _OfferSlot, seller: Seller, scenario: str,
    first_day: date, reference: date, rng: Random,
) -> Listing:
    published = (reference - timedelta(days=rng.randint(4, 16)) if slot.scarce
                 else first_day + timedelta(days=rng.randint(0, 18)))
    context = {"product": slot.family.name, "condition": "novo" if slot.condition == "new" else "usado",
               "region": slot.region}
    incomplete = scenario == "incomplete" or (scenario == "mixed" and rng.random() < 0.30)
    sparse = incomplete or (scenario not in {"healthy", "contradictory"} and rng.random() < 0.035)
    description = (None if rng.random() < 0.45 else rng.choice(SHORT_DESCRIPTIONS)) if sparse else (
        rng.choice(DESCRIPTIONS).format(**context)
    )
    price_factor = rng.uniform(1.30, 1.80) if scenario in {"overpriced", "mixed", "contradictory"} else (
        rng.triangular(0.72, 1.28, 1.0)
    )
    condition_factor = 1.24 if slot.condition == "new" else 1.0
    price = round(slot.base_price_brl * condition_factor * price_factor / 5) * 500
    return Listing(
        _stable_id(seed, f"listing/{index}"), seller.id, slot.family.category_id, slot.family.id, slot.region,
        slot.condition, rng.choice(TITLES).format(**context), description, price + rng.choice((0, 90, 99)),
        rng.randint(0, 1) if sparse else rng.randint(2, 9), utc_midnight(published),
    )


def _make_conversation(
    seed: int, key: str, listing: Listing, product: str, buyer_key: str, started: datetime, cutoff: datetime,
    reply_probability: float, late_probability: float, rng: Random,
) -> tuple[Conversation, list[Message], bool]:
    conversation = Conversation(_stable_id(seed, key), listing.id, buyer_key, started)
    messages = [Message(_stable_id(seed, f"{key}/buyer"), conversation.id, "buyer", started,
                        rng.choice(BUYER_MESSAGES).format(product=product))]
    if rng.random() >= reply_probability:
        return conversation, messages, False
    minutes = rng.randint(2_881, 6_480) if rng.random() < late_probability else rng.randint(8, 2_760)
    reply = started + timedelta(minutes=minutes)
    if reply >= cutoff:
        return conversation, messages, False
    messages.append(Message(_stable_id(seed, f"{key}/seller"), conversation.id, "seller", reply,
                            rng.choice(SELLER_MESSAGES)))
    follow_up = reply + timedelta(minutes=rng.randint(3, 210))
    if follow_up < cutoff and rng.random() < 0.34:
        messages.append(Message(_stable_id(seed, f"{key}/follow-up"), conversation.id, "buyer", follow_up,
                                rng.choice(BUYER_FOLLOW_UPS)))
    return conversation, messages, reply.date() == started.date()


def _listing_history(
    seed: int, listing: Listing, product: str, scenario: str, needs_reply_improvement: bool,
    reference: date, rng: Random,
) -> tuple[list[MetricDay], list[Conversation], list[Message]]:
    metric_days, conversations, messages = [], [], []
    cutoff = utc_midnight(reference)
    # Category, price tier, listing variation and weekday generate overlapping traffic distributions.
    category_demand = {"electronics": 1.25, "home": 1.12, "books": 0.76, "instruments": 0.82}
    traffic = exp(rng.gauss(log(21), 0.43)) * category_demand.get(listing.category_id, 1.0)
    if scenario == "low_traffic":
        traffic *= rng.uniform(0.08, 0.28)
    rate = rng.uniform(0.035, 0.092)
    if scenario in {"overpriced", "low_contact_rate", "mixed", "incomplete"}:
        rate *= rng.uniform(0.18, 0.60)
    if scenario == "contradictory":
        rate *= rng.uniform(1.45, 1.85)
    low_response = scenario in {"unanswered", "mixed"}
    reply_probability = (rng.uniform(0.22, 0.49) if low_response else
                         rng.uniform(0.64, 0.82) if needs_reply_improvement else rng.uniform(0.83, 0.98))
    late_probability = 0.56 if low_response or needs_reply_improvement else 0.13
    intermittent = rng.random() < 0.07
    track_sales = rng.random() >= 0.21
    past_buyers: list[str] = []
    day = listing.published_at.date()
    while day < reference:
        demand = 1.18 if day.weekday() >= 5 else 0.94
        recent_downturn = scenario == "category_downturn" and (reference - day).days <= 21
        if recent_downturn:
            demand *= 0.53
        views = round(traffic * demand * rng.uniform(0.47, 1.55)) if rng.random() > 0.017 else 0
        daily_rate = rate * (0.63 if recent_downturn else 1.0) * rng.uniform(0.78, 1.26)
        expected_contacts = views * daily_rate
        contact_count = min(views, int(expected_contacts) + (rng.random() < expected_contacts % 1))
        sales = 0
        for index in range(contact_count):
            key = f"{listing.id}/{day.isoformat()}/{index}"
            buyer = (rng.choice(past_buyers) if past_buyers and rng.random() < 0.18
                     else _stable_id(seed, f"{key}/buyer-key"))
            past_buyers.append(buyer)
            started = utc_midnight(day) + timedelta(seconds=rng.randint(28_800, 82_800))
            conversation, thread, same_day_reply = _make_conversation(
                seed, key, listing, product, buyer, started, cutoff, reply_probability, late_probability, rng,
            )
            conversations.append(conversation)
            messages.extend(thread)
            if same_day_reply and rng.random() < 0.085:
                sales += 1
        missing_probability = 0.40 if scenario == "insufficient_evidence" else 0.11 if intermittent else 0.0
        if rng.random() >= missing_probability:
            observed = sales if track_sales and rng.random() > 0.045 else None
            metric_days.append(MetricDay(listing.id, day, views, observed))
        day += timedelta(days=1)
    return metric_days, conversations, messages


def generate_marketplace(seed: int, reference_date: date) -> SeedBundle:
    if not 0 <= seed < 2**63:
        raise ValueError("Seed must be a nonnegative signed 64-bit integer.")
    if reference_date.toordinal() <= HISTORY_DAYS + 365:
        raise ValueError("Reference date is too early for the configured history.")
    first_day = reference_date - timedelta(days=HISTORY_DAYS)
    rng = Random(seed)
    categories, families, slots = _build_catalog(rng)
    scenarios = _assign_scenarios(slots, rng)
    sellers, seller_slots = _assign_sellers(seed, first_day, scenarios, rng)
    listings, metrics, conversations, messages, labels = [], [], [], [], []
    for index, (slot, scenario, seller_slot) in enumerate(zip(slots, scenarios, seller_slots, strict=True)):
        listing = _listing(seed, index, slot, seller_slot.seller, scenario, first_day, reference_date, rng)
        days, threads, thread_messages = _listing_history(
            seed, listing, slot.family.name, scenario, seller_slot.recurring_reply_problem, reference_date, rng,
        )
        factors = _FACTORS[scenario]
        if seller_slot.recurring_reply_problem:
            factors += ("Seller has a recurring reply-delay profile across listings",)
        labels.append(EvaluationLabel(listing.id, scenario, factors, _UNSUPPORTED))
        listings.append(listing)
        metrics.extend(days)
        conversations.extend(threads)
        messages.extend(thread_messages)
    rng.shuffle(listings)
    return SeedBundle(Dataset(
        DatasetIdentity(seed, GENERATOR_VERSION, reference_date), tuple(categories), tuple(families), tuple(sellers),
        tuple(listings), tuple(metrics), tuple(conversations), tuple(messages),
    ), tuple(labels))
