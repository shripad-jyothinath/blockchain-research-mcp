"""Reputation filtering, predatory venue blocking, and blockchain domain classification.

Ensures every paper admitted into the corpus is a real, peer-reviewed or high-signal
scholarly work rather than random internet PDFs or predatory paper-mill output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..normalize import is_likely_english

# Known predatory / paper-mill / vanity OpenAlex source IDs observed in blockchain searches
BLOCKED_SOURCE_IDS: frozenset[str] = frozenset({
    "S2764566388",  # International Journal for Research in Applied Science and Engineering Technology (IJRASET)
    "S4210240841",  # INTERANTIONAL JOURNAL OF SCIENTIFIC RESEARCH IN ENGINEERING AND MANAGEMENT
    "S4210207214",  # International Journal For Multidisciplinary Research (IJFMR)
    "S4210201094",  # International Journal of Advanced Research in Science Communication and Technology (IJARSCT)
    "S4387282513",  # International Research Journal of Modernization in Engineering Technology and Science (IRJMETS)
    "S5406990484",  # International Journal of Engineering Research and Science & Technology
    "S120683614",   # Security and Communication Networks (Hindawi delisted)
    "S235346",      # Wireless Communications and Mobile Computing (Hindawi delisted)
    "S4387278942",  # Advances in Economics Management and Political Sciences (low-bar conf proceedings)
    "S2764360368",  # International Journal of Intelligent Systems and Applications in Engineering
})

# Generic unreviewed upload/preprint repositories that require strong citation proof (>= 5)
UNREVIEWED_REPO_SOURCE_IDS: frozenset[str] = frozenset({
    "S4306400562",  # Zenodo
    "S4306525896",  # Research Square
    "S4306401127",  # OSF Preprints
    "S6309402219",  # Preprints.org
    "S4306402512",  # HAL
    "S7407153859",  # TechRxiv
    "S7407155611",  # CORDIS
    "S4210172589",  # SSRN Electronic Journal (keep classic high-cited SSRN e.g. Bitcoin/DeFi, drop 0-cite noise)
    "S4306401271",  # RePEc
    "S7407122630",  # AIS Electronic Library
})

# Flagship cryptography, security, distributed systems, and blockchain sources
FLAGSHIP_SOURCE_IDS: frozenset[str] = frozenset({
    "S2764847869",  # IACR Cryptology ePrint Archive
    "S4306400194",  # arXiv
    "S4377196569",  # DROPS (Schloss Dagstuhl / LIPIcs)
    "S4393917527",  # ACM CCS
    "S4210233669",  # IEEE S&P
    "S4306421123",  # USENIX Security
    "S7407086807",  # ACM PODC
    "S7407105243",  # ACM AFT
    "S4306418423",  # Financial Cryptography
    "S133795288",   # IEEE TDSC
    "S61310614",    # IEEE TIFS
    "S4363608612",  # IEEE ICBC
    "S7407085887",  # IEEE Blockchain
    "S4210227578",  # Blockchain Research and Applications (Elsevier)
    "S4387283489",  # Distributed Ledger Technologies Research and Practice (ACM)
    "S2480266640",  # IEEE Internet of Things Journal
    "S2485537415",  # IEEE Access
    "S196734849",   # Scientific Reports
    "S4363608016",  # IEEE TrustCom
    "S4210212584",  # Frontiers in Blockchain
})

FLAGSHIP_VENUE_PATTERNS = re.compile(
    r"(?:"
    r"iacr|cryptology eprint|crypto\b|eurocrypt|asiacrypt|journal of cryptology|"
    r"ieee symposium on security and privacy|acm sigsac|ccs\b|usenix security|ndss|"
    r"network and distributed system security|financial cryptography|"
    r"advances in financial technologies|podc|disc\b|sosp\b|osdi\b|nsdi\b|sigcomm|"
    r"vldb|sigmod|icse\b|fse\b|ase\b|issta\b|acm computing surveys|"
    r"ieee communications surveys|ieee transactions on dependable and secure|"
    r"ieee transactions on information forensics|ieee transactions on parallel and distributed|"
    r"ieee transactions on network and service|ieee internet of things|"
    r"blockchain research and applications|distributed ledger technologies|"
    r"ieee international conference on blockchain|computers & security|"
    r"future generation computer systems|management science|journal of finance|"
    r"journal of financial economics|review of financial studies|ledger\b|arxiv"
    r")",
    re.I,
)

BLOCKED_VENUE_PATTERNS = re.compile(
    r"(?:"
    r"ijraset|ijsrem|ijfmr|irjmets|ijarsct|jetir|irjet|ijert|ijrpr|ijsrp|ijcsmc|ijarcce|"
    r"interantional journal|"
    r"international journal for research in applied science|"
    r"international journal for multidisciplinary research|"
    r"international journal of scientific research in engineering|"
    r"international journal of advanced research in science|"
    r"international research journal of modernization|"
    r"international journal of innovative research in|"
    r"international journal of engineering research|"
    r"security and communication networks|"
    r"advances in economics, management and political sciences|"
    r"atlantis press|hindawi"
    r")",
    re.I,
)

BOILERPLATE_TITLE_RE = re.compile(
    r"^(?:"
    r"frontmatter|front matter|backmatter|table of contents|author index|subject index|"
    r"call for papers|editorial|preface|erratum|corrigendum|correction to|retraction|"
    r"list of reviewers|program committee|proceedings of the|cover image|title page"
    r")\b",
    re.I,
)

BIO_MED_NOISE_RE = re.compile(
    r"\b(?:hepatology|liver|patient|patients|clinical|tumor|tumour|cancer|genome|genomic|"
    r"dna|rna|protein|microbial|sequencing|pathology|hospital|surgery|diagnosis|therapy|therapeutic)\b",
    re.I,
)
STRONG_BLOCKCHAIN_RE = re.compile(
    r"\b(?:blockchain|smart contract|cryptocurrency|bitcoin|ethereum|zero[- ]knowledge|"
    r"zk[- ]?snark|byzantine fault|distributed ledger|decentralized finance)\b",
    re.I,
)

TRUSTED_PUBLISHERS = (
    "institute of electrical and electronics engineers",
    "ieee",
    "association for computing machinery",
    "springer",
    "elsevier",
    "wiley",
    "oxford university press",
    "cambridge university press",
    "nature portfolio",
    "nature publishing",
    "usenix",
    "internet society",
    "iacr",
    "cryptology eprint",
    "arxiv",
    "taylor & francis",
    "informa",
    "sage",
    "mit press",
    "siam",
    "informs",
    "aaai",
    "mdpi",
    "frontiers media",
    "world scientific",
    "ios press",
    "de gruyter",
    "emerald",
    "schloss dagstuhl",
    "lipics",
    "now publishers",
)

ALLOWED_WORK_TYPES = frozenset({"article", "conference-paper", "preprint", "review", "book-chapter"})

# Domain relevance regex for filtering broad / cross-disciplinary pools (strict word boundaries!)
BLOCKCHAIN_DOMAIN_RE = re.compile(
    r"\b(?:"
    r"blockchain\w*|distributed ledger\w*|smart contract\w*|cryptocurrenc\w*|bitcoin\w*|ethereum|solana|polkadot|"
    r"cardano|algorand|avalanche|hyperledger|solidity|ethereum virtual machine|move language|"
    r"zero[- ]knowledge|zk[- ]?snark\w*|zk[- ]?stark\w*|zk[- ]?vm|zk[- ]?rollup\w*|zkp|plonk|groth16|bulletproof\w*|"
    r"folding scheme|verifiable computation|verifiable delay function\w*|verifiable random function\w*|"
    r"byzantine fault\w*|pbft|hotstuff|tendermint|nakamoto consensus|proof[- ]of[- ]stake|"
    r"proof[- ]of[- ]work|proof[- ]of[- ]authority|dag[- ]bft|finality gadget|consensus protocol\w*|"
    r"distributed consensus|state machine replication|"
    r"decentralized finance|defi|automated market maker\w*|constant function market maker\w*|cfmm|"
    r"uniswap|stablecoin\w*|flash loan\w*|liquidity pool\w*|lending protocol\w*|decentralized exchange\w*|"
    r"maximal extractable value|miner extractable value|proposer[- ]builder separation|"
    r"front[- ]running|sandwich attack\w*|eip[- ]?1559|fee market\w*|gas fee\w*|gas optimization|"
    r"layer[- ]?2|optimistic rollup\w*|fraud proof\w*|state channel\w*|payment channel\w*|lightning network|"
    r"data availability sampling|sharding|cross[- ]chain|blockchain bridge\w*|atomic swap\w*|htlc|"
    r"reentrancy|decentralized autonomous organization\w*|non[- ]fungible token\w*|erc[- ]?20|erc[- ]?721|"
    r"threshold signature\w*|distributed key generation|bls signature\w*|multi[- ]party computation|"
    r"homomorphic encryption|secret sharing|oblivious transfer|bilinear pairing\w*|schnorr|"
    r"ecdsa|elliptic curve cryptograph\w*|post[- ]quantum cryptograph\w*|lattice[- ]based cryptograph\w*|"
    r"commitment scheme\w*|kzg|merkle tree\w*|merkle patricia|verkle|"
    r"digital signature\w*|signature scheme\w*|public[- ]key cryptograph\w*|group signature\w*|"
    r"blind signature\w*|attribute[- ]based encryption|garbled circuit\w*|private information retrieval|"
    r"secure multiparty|cryptosystem\w*|cryptographic hash|hash function\w*|distributed hash table\w*|"
    r"electronic cash|e-cash|paxos|raft consensus|key exchange protocol\w*|"
    r"cryptographic protocol\w*|cryptographic primitive\w*|ring signature\w*|confidential transaction\w*|"
    r"tornado cash|stealth address\w*|account abstraction|"
    r"decentralized identity|self[- ]sovereign identity|verifiable credential\w*|sybil attack\w*|eclipse attack\w*|"
    r"tokenomics|web3|web 3\.0|cbdc|central bank digital currency|digital currency|libp2p|gossipsub|"
    r"x402|a402|erc[- ]?8004|eip[- ]?7702|eip[- ]?4844|eip[- ]?7623|eip[- ]?7825|agentic payment\w*|agent commerce|"
    r"bitvm\w*|risc0|sp1|jolt|plonky\w*|circom|noir|ml[- ]?dsa|ml[- ]?kem|slh[- ]?dsa|fn[- ]?dsa|"
    r"dilithium|kyber|falcon|layerzero|wormhole|hyperlane|axelar|agentbank|flashbots"
    r")\b",
    re.I,
)

# Subdomain taxonomy tags for developer filtering (strict word boundaries!)
CATEGORY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("zkp", re.compile(r"\b(?:zero[- ]knowledge|zk[- ]?snark\w*|zk[- ]?stark\w*|zk[- ]?vm|zkp|plonk\w*|groth16|bulletproof\w*|halo2|kzg|lookup argument\w*|folding scheme\w*|polynomial commitment\w*|arithmetic circuit\w*|r1cs|verifiable computation|sp1|jolt|risc0|circom|noir)\b", re.I)),
    ("consensus", re.compile(r"\b(?:byzantine fault\w*|pbft|hotstuff|tendermint|nakamoto|proof[- ]of[- ]stake|proof[- ]of[- ]work|proof[- ]of[- ]authority|consensus protocol\w*|distributed consensus|dag[- ]bft|finality|bft|state machine replication|verifiable random function\w*|vrf|vdf|raft|paxos)\b", re.I)),
    ("smart-contracts", re.compile(r"\b(?:smart contract\w*|solidity|ethereum virtual machine|evm|vyper|move language|bytecode|reentrancy|static analysis|symbolic execution|fuzzing|formal verification|gas optimization|vulnerability detection|slither|mythril|securify|eip[- ]?7702|erc[- ]?4337|erc[- ]?8004)\b", re.I)),
    ("defi", re.compile(r"\b(?:decentralized finance|defi|automated market maker\w*|amm|cfmm|uniswap|stablecoin\w*|flash loan\w*|liquidity pool\w*|lending protocol\w*|decentralized exchange\w*|dex|yield farming|impermanent loss|chainlink|liquidation|x402|a402|agentbank|agentic payment\w*)\b", re.I)),
    ("mev", re.compile(r"\b(?:maximal extractable value|miner extractable value|mev|proposer[- ]builder|pbs|front[- ]running|sandwich attack\w*|arbitrage|mempool|eip[- ]?1559|fee market\w*|transaction ordering|order flow|flashbots)\b", re.I)),
    ("layer2", re.compile(r"\b(?:layer[- ]?2|rollup\w*|optimistic rollup\w*|zk[- ]?rollup\w*|fraud proof\w*|validity proof\w*|state channel\w*|payment channel\w*|lightning network|plasma|sidechain\w*|data availability|sharding|proto[- ]danksharding|eip[- ]?4844|bitvm\w*|scalability)\b", re.I)),
    ("security", re.compile(r"\b(?:vulnerability|exploit\w*|51% attack|double[- ]spend\w*|selfish mining|sybil|eclipse attack\w*|security audit\w*|anomaly detection|phishing|rug pull\w*|ponzi|honeypot\w*|malware|fraud detection)\b", re.I)),
    ("privacy", re.compile(r"\b(?:privacy[- ]preserving|anonymous|anonymity|ring signature\w*|confidential transaction\w*|mixer|tornado cash|mimblewimble|stealth address\w*|unlinkability|monero|zcash|zerocash|differential privacy)\b", re.I)),
    ("cryptography", re.compile(r"\b(?:threshold signature\w*|distributed key generation|dkg|bls signature\w*|ecdsa|schnorr|multi[- ]party computation|mpc|homomorphic encryption|fhe|post[- ]quantum|lattice[- ]based|bilinear pairing\w*|elliptic curve|merkle|verkle|commitment scheme\w*|oblivious transfer|ml[- ]?dsa|ml[- ]?kem|slh[- ]?dsa|fn[- ]?dsa|dilithium|kyber|falcon)\b", re.I)),
    ("interoperability", re.compile(r"\b(?:cross[- ]chain|interoperability|blockchain bridge\w*|atomic swap\w*|htlc|hashed timelock|light client\w*|ibc|relay chain\w*|polkadot|cosmos|layerzero|wormhole|hyperlane|axelar)\b", re.I)),
    ("identity-governance", re.compile(r"\b(?:decentralized identity|self[- ]sovereign|verifiable credential\w*|dao|decentralized autonomous|quadratic voting|tokenomics|incentive mechanism\w*|account abstraction|erc[- ]?4337|erc[- ]?8004|eip[- ]?7702)\b", re.I)),
    ("p2p-networking", re.compile(r"\b(?:peer[- ]to[- ]peer|p2p|gossip\w*|libp2p|block propagation|network topology|compact block\w*|mempool sync|erlay)\b", re.I)),
]


@dataclass(frozen=True)
class ReputationDecision:
    accepted: bool
    tier: str  # "flagship" | "peer_reviewed" | "cited_scholarly" | "rejected"
    score: float
    reason: str
    categories: list[str]


def classify_categories(title: str, abstract: str) -> list[str]:
    text = f"{title}\n{abstract}"
    cats = [name for name, pat in CATEGORY_PATTERNS if pat.search(text)]
    return cats or ["general-blockchain"]


def is_trusted_publisher(publisher: str | None, source_name: str | None = None) -> bool:
    p = (publisher or "").lower()
    s = (source_name or "").lower()
    if any(tp in p for tp in TRUSTED_PUBLISHERS):
        return True
    venue_trust_markers = (
        "ieee ",
        "acm ",
        "usenix",
        "iacr",
        "ndss",
        "lecture notes in computer science",
        "communications in computer and information science",
        "springer",
        "elsevier",
        "procedia computer science",
        "future generation computer systems",
        "computers & security",
        "journal of parallel and distributed computing",
        "sensors",
        "electronics",
        "applied sciences",
        "mathematics",
        "cryptography",
        "ledger",
    )
    return any(m in s for m in venue_trust_markers)


def evaluate_paper(
    *,
    title: str,
    abstract: str,
    work_type: str,
    language: str | None,
    is_retracted: bool,
    citations: int,
    year: int | None,
    authors_count: int,
    source_id: str | None,
    source_name: str | None,
    source_type: str | None,
    publisher: str | None,
    source_h_index: int = 0,
    source_2yr_citedness: float = 0.0,
    has_blockchain_topic: bool = False,
    doi: str | None = None,
    arxiv_id: str | None = None,
    iacr_id: str | None = None,
) -> ReputationDecision:
    """Apply strict scholarly quality & domain relevance checks."""
    if is_retracted:
        return ReputationDecision(False, "rejected", 0.0, "retracted", [])
    if work_type not in ALLOWED_WORK_TYPES:
        return ReputationDecision(False, "rejected", 0.0, f"disallowed_type:{work_type}", [])
    if language and language.lower() not in ("en", "eng", "und"):
        return ReputationDecision(False, "rejected", 0.0, f"non_english:{language}", [])
    t = (title or "").strip()
    a = (abstract or "").strip()
    if len(t) < 10 or len(a) < 80:
        return ReputationDecision(False, "rejected", 0.0, "missing_title_or_abstract", [])
    if not is_likely_english(t, a):
        return ReputationDecision(False, "rejected", 0.0, "non_english_heuristic", [])
    if BOILERPLATE_TITLE_RE.match(t):
        return ReputationDecision(False, "rejected", 0.0, "boilerplate_title", [])
    if authors_count <= 0:
        return ReputationDecision(False, "rejected", 0.0, "no_authors", [])

    sid = (source_id or "").split("/")[-1]
    sname = source_name or ""
    pub = publisher or ""

    # Block predatory / paper-mill venues
    if sid in BLOCKED_SOURCE_IDS or BLOCKED_VENUE_PATTERNS.search(sname) or BLOCKED_VENUE_PATTERNS.search(pub):
        return ReputationDecision(False, "rejected", 0.0, f"blocked_venue:{sname or sid}", [])

    # Reject biomedical/clinical false positives unless explicitly blockchain/ZKP/DeFi
    if (BIO_MED_NOISE_RE.search(t) or BIO_MED_NOISE_RE.search(a)) and not (
        STRONG_BLOCKCHAIN_RE.search(t) or STRONG_BLOCKCHAIN_RE.search(a)
    ):
        return ReputationDecision(False, "rejected", 0.0, "biomed_false_positive", [])

    # Require domain relevance unless it's explicitly a core blockchain topic T10270
    domain_match = bool(BLOCKCHAIN_DOMAIN_RE.search(t) or BLOCKCHAIN_DOMAIN_RE.search(a))
    if not has_blockchain_topic and not domain_match:
        return ReputationDecision(False, "rejected", 0.0, "off_domain", [])
    # Even inside T10270, guard against pure non-technical fluff without blockchain signal if 0 citations
    if not domain_match and citations < 2:
        return ReputationDecision(False, "rejected", 0.0, "weak_domain_match_uncited", [])

    # Unreviewed generic repositories require real scholarly citation validation
    if sid in UNREVIEWED_REPO_SOURCE_IDS:
        min_cites = 10 if sid in {"S4306400562", "S7407155611"} else 4
        if citations < min_cites:
            return ReputationDecision(False, "rejected", 0.0, f"unreviewed_repo_low_cites:{sname}", [])

    # Determine tier
    yr = year or 0
    is_recent = yr >= 2024
    trusted_pub = is_trusted_publisher(pub, sname)
    flagship_venue = (sid in FLAGSHIP_SOURCE_IDS) or bool(FLAGSHIP_VENUE_PATTERNS.search(sname))
    has_id = bool(doi or arxiv_id or iacr_id)

    tier = "rejected"
    if flagship_venue or citations >= 25:
        # For arXiv / IEEE Access / generic flagship: still require either domain_match or >=1 cite or recent
        if sid == "S4306400194" and not domain_match and citations == 0:
            return ReputationDecision(False, "rejected", 0.0, "arxiv_weak_match", [])
        tier = "flagship"
    elif (trusted_pub or (source_2yr_citedness >= 1.5 and source_h_index >= 15)) and (
        citations >= 1 or (is_recent and work_type in {"article", "conference-paper", "review"})
    ):
        tier = "peer_reviewed"
    elif citations >= 2 and (has_id or sname):
        tier = "cited_scholarly"
    elif citations >= 1 and has_id and sname and source_type in {"journal", "conference"}:
        tier = "cited_scholarly"
    else:
        return ReputationDecision(False, "rejected", 0.0, "insufficient_reputation_signals", [])

    # Compute scalar reputation score (used as tie-breaker / quality prior)
    import math
    tier_base = {"flagship": 3.0, "peer_reviewed": 2.0, "cited_scholarly": 1.0}[tier]
    cite_bonus = math.log1p(max(0, citations)) * 0.85
    venue_bonus = min(2.0, math.log1p(max(0.0, source_2yr_citedness)) * 0.6)
    rep_score = round(tier_base + cite_bonus + venue_bonus, 4)

    cats = classify_categories(t, a)
    return ReputationDecision(True, tier, rep_score, "ok", cats)
