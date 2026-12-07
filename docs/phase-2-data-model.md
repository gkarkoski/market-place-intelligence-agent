# Phase 2 Data Model

The runtime SQLite database contains synthetic marketplace facts. Analysis and seed use cases depend on typed read and write ports. The SQLite adapter maps rows to domain objects and the CLI opens query connections in read-only mode. The standard library `sqlite3` module handles persistence.

| Table | Key and purpose |
|---|---|
| `categories` | Text primary key and unique category name |
| `product_families` | Text primary key and category foreign key. A family represents equivalent specifications, such as a fixed model, size or capacity |
| `sellers` | Text primary key and creation timestamp |
| `listings` | Text primary key, seller and category foreign keys, and a composite family/category foreign key. Stores region, condition, title, optional description, integer price in BRL cents, photo count and publication time |
| `listing_metric_days` | Listing foreign key and UTC day form the primary key. Stores views and nullable observed sales |
| `conversations` | Text primary key, listing foreign key, synthetic buyer key and opening timestamp |
| `messages` | Text primary key, conversation foreign key, buyer or seller role, timestamp and text |
| `seed_metadata` | Single row with the seed, generator version, reference date, listing count and SHA-256 fingerprint |

Timestamps use whole UTC seconds. Each connection enables foreign key enforcement and uses a five-second busy timeout. File-based migration enables WAL where supported. Versioned migrations use `PRAGMA user_version`. Schema and seed writes each have a `BEGIN IMMEDIATE` transaction. The seed transaction checks cross-table chronology and observed counts before committing, and rolls back all marketplace rows if it fails. The fingerprint covers the seed identity and canonical persisted rows ordered by primary key. An existing dataset with a conflicting identity, a changed fingerprint or rows without seed metadata is rejected.

## Metric definitions

- **Time bounds.** The observation window uses whole UTC days in `[start, end)`. The analysis cutoff, `as_of`, determines which replies are visible and which listings were available for comparison. The CLI defaults to midnight UTC at `end` for explicit windows. An explicit later cutoff may mature more conversations or admit listings published after the window ended, up to the dataset snapshot. With no explicit dates or cutoff, the default is 28 days ending at the snapshot. A listing published after midnight contributes its first full day starting the following day. The generator publishes listings at UTC midnight.
- **Views and contacts.** The numerator counts distinct `buyer_key` values per listing whose conversations opened on eligible days within the window. The rate uses the matching view total when all expected days are covered and views are positive. An absent row means missing coverage. A row with zero views is a measured zero. The `contact_rate_undefined_reason` field follows this order: `no_expected_days` when the window has no eligible listing days, `no_coverage` when no expected day is recorded, `partial_coverage` when some expected days are missing, and `zero_views` when every expected day is covered but the total is zero. A defined rate omits this field in JSON. Partial counts retain their observed values and coverage; contacts in uncovered days never produce a partial-denominator rate.
- **Reply SLA.** An opening within the window becomes eligible when its SLA deadline is strictly before `as_of`. The first seller reply strictly before `as_of` is on time if it is at or before the deadline, and late otherwise. `no_reply` means no reply was observed before the cutoff. A later reply may change that classification. `not_yet_eligible` counts conversations with deadline at or after the cutoff, including those with an early reply already observed. These conversations are excluded from all four denominators. The eligible total is partitioned by `on_time`, `late` and `no_reply`. The rates are `on_time_reply_rate = on_time / eligible`, `late_reply_rate = late / eligible`, `unanswered_rate = no_reply / eligible`, and `sla_breach_rate = (late + no_reply) / eligible`. All four rates are undefined when the eligible total is zero.
- **Sales.** Coverage is tracked independently. A day may have known zero sales or unknown sales. Counts include only observed days and are reported with their coverage. In the generator, an observed sale follows a same-day seller reply. Contact rates measure contacts rather than transactions.
- **Price comparison.** Peers share the product family, category, condition and region, were published before `as_of`, and exclude the subject listing. The result includes these criteria, `as_of`, `sample_size`, `distinct_seller_count` from the same sample, and `price_basis = static_snapshot_asking_prices`. The median is undefined below the configured sample minimum. Deviation is `(price - median) / median` when the median is defined and positive. Four rare families deliberately have five listings each, leaving at most four peers per subject. The synthetic baseline assumes fixed prices, including in historical cohorts. The median summarizes asking prices and does not establish a historical sale price, completed transaction value, or fair market value.

The seed varies product prices, traffic, conversation likelihood and seller reply behavior across categories, weekdays and listings. Selected regional category groups share a decline during the final 21 days. Recurring seller reply profiles affect multiple listings. Listing IDs are stable opaque identifiers, scenario assignment is shuffled, and Brazilian Portuguese text comes from templates shared across scenarios. These are synthetic test assumptions. Observed associations alone cannot establish the cause of an outcome.

## Evaluation isolation and quality audit

The JSON export contains the same fingerprint as the runtime database, plus one label per listing. A label records the primary synthetic scenario, intentionally injected factors, observations computed from the persisted data at the default 28-day window, and conclusions the data cannot support. The runtime repository reads only SQLite and does not depend on the evaluation file. The seed commits the database before atomically replacing the JSON, so a failed export can be recovered by rerunning the same seed.

`dataset-quality` checks the fingerprint and label coverage, counts the actual rows and scenarios, reports seller and product-segment sizes, summarizes BRL prices, and audits view, contact, response and sales coverage. The pooled contact rate uses only listings with defined rates. The audit also checks SQLite integrity, references and cross-table chronology. Reports and generated data are local artifacts.

## Phase 2 acceptance evidence

The maintainer approved the completed phase after manual PowerShell checks. The seed reported `reused` with 1,000 listings. Listing reads worked, and the metrics command preserved `null` for unknown values and enforced the configurable comparable-sample threshold. The offline suite passed 75 tests on Windows with Python 3.12.10 and SQLite 3.49.1.

| Final regression | Observed result |
|---|---|
| Listing `038d4d5ec7475cf6979005a6438108d3` at the default window and 48-hour SLA | 16 on-time and two late replies out of 18 eligible conversations. `unanswered_rate` is 0, and `sla_breach_rate` is 2/18. The price benchmark used 35 listings from 28 sellers. |
| Listing `12821af187295d35b0710cee980cb3bf` at the same window and SLA | Three on-time and one late reply out of four eligible conversations. `unanswered_rate` is 0, and `sla_breach_rate` is 1/4. Contact rate is undefined with reason `no_coverage`. Four comparables are below the default minimum of five. |
| Listing `28a8265559695e909bd8e45062a3366a` for `[2026-10-06, 2026-10-13)` | The implicit cutoff and explicit `--as-of 2026-10-13` both returned 10 comparables from nine sellers. An explicit cutoff of 2026-12-01 returned 29 comparables from 24 sellers. |

The SQLite file remained byte-identical through the final corrections. Its logical dataset fingerprint is `4f0ffe6ca2133839cbfd254ad5d653744d916fe47e3c031fe76896672553fe9e`. SQLite integrity returned `ok`, and the audits found zero foreign-key or temporal violations. The refreshed quality report and evaluation observations retain this fingerprint and all 1,000 original listing-to-label assignments.

## Baseline limitations and follow-up work

- Preserve baseline v1 (seed 42, generator version 1, cutoff 2026-12-01). A separate v2 could add context-conditioned dialogues, negotiations and counteroffers, price and shipping objections, multiple seller turns, explicit withdrawals and abandonment patterns. The short v1 conversations support timing tests and basic topic recognition, with limited qualitative coverage.
- Phase 8 should use an independent evaluation dataset and seeds distinct from development to test generalization. Version the ground-truth format, verify individual listing-to-label assignments, and detect swaps that preserve overall scenario totals using an independent deterministic reference or a trusted manifest. Evaluate shortcuts and prevent label leakage. The current fingerprint identifies the SQLite facts; it does not authenticate individual labels.
- The median is sensitive to sample composition. Prices are static. Sales observation is incomplete and sales cannot be attributed to individual conversations. Observed metrics alone cannot establish causality.
