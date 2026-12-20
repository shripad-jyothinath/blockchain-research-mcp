"""Unit tests for reputation filtering, predatory blocking, and domain classification."""

from blockchain_research_mcp.pipeline.reputation import classify_categories, evaluate_paper


def test_accepts_flagship_zkp_paper():
    dec = evaluate_paper(
        title="Zerocash: Decentralized Anonymous Payments from Bitcoin",
        abstract="We construct a decentralized anonymous payment scheme that provides strong privacy guarantees on top of Bitcoin using zk-SNARKs and cryptographic commitments.",
        work_type="conference-paper",
        language="en",
        is_retracted=False,
        citations=2500,
        year=2014,
        authors_count=6,
        source_id="S4210233669",
        source_name="IEEE Symposium on Security and Privacy (S&P)",
        source_type="conference",
        publisher="IEEE Computer Society",
        source_h_index=264,
        source_2yr_citedness=10.5,
        has_blockchain_topic=True,
        doi="10.1109/sp.2014.36",
    )
    assert dec.accepted
    assert dec.tier == "flagship"
    assert "zkp" in dec.categories
    assert "privacy" in dec.categories


def test_rejects_predatory_paper_mill():
    dec = evaluate_paper(
        title="Blockchain Based Supply Chain Management System Using Smart Contracts",
        abstract="In this paper we propose a blockchain system for supply chain tracking using smart contracts on Ethereum.",
        work_type="article",
        language="en",
        is_retracted=False,
        citations=3,
        year=2023,
        authors_count=2,
        source_id="S2764566388",
        source_name="International Journal for Research in Applied Science and Engineering Technology",
        source_type="journal",
        publisher="IJRASET",
        source_h_index=49,
        source_2yr_citedness=0.64,
        has_blockchain_topic=True,
        doi="10.22214/ijraset.2023.1234",
    )
    assert not dec.accepted
    assert "blocked_venue" in dec.reason


def test_rejects_zero_cite_zenodo_upload():
    dec = evaluate_paper(
        title="Blockchain Consensus Protocols Overview",
        abstract="This report summarizes proof of work and proof of stake consensus protocols for distributed ledgers.",
        work_type="article",
        language="en",
        is_retracted=False,
        citations=0,
        year=2024,
        authors_count=1,
        source_id="S4306400562",
        source_name="Zenodo",
        source_type="repository",
        publisher="CERN",
        source_h_index=271,
        source_2yr_citedness=0.11,
        has_blockchain_topic=True,
        doi="10.5281/zenodo.12345",
    )
    assert not dec.accepted


def test_rejects_retracted_and_non_english():
    dec1 = evaluate_paper(
        title="Retracted Blockchain Study on Smart Contracts",
        abstract="This paper investigates smart contract security vulnerabilities on Ethereum networks with formal methods.",
        work_type="article",
        language="en",
        is_retracted=True,
        citations=100,
        year=2021,
        authors_count=2,
        source_id="S2485537415",
        source_name="IEEE Access",
        source_type="journal",
        publisher="IEEE",
        has_blockchain_topic=True,
    )
    assert not dec1.accepted

    dec2 = evaluate_paper(
        title="Analisis Perbandingan Keamanan Smart Contract Ethereum Menggunakan Slither",
        abstract="Penelitian ini membahas analisis keamanan smart contract pada jaringan Ethereum dengan metode statis.",
        work_type="article",
        language="eng",
        is_retracted=False,
        citations=5,
        year=2023,
        authors_count=2,
        source_id=None,
        source_name="Journal of Informatics",
        source_type="journal",
        publisher="Springer",
        has_blockchain_topic=True,
    )
    assert not dec2.accepted


def test_classify_categories():
    cats = classify_categories(
        "Optimal MEV Extraction and Proposer-Builder Separation in Rollups",
        "We analyze sandwich attacks, order flow auctions, and optimistic rollup sequencing under EIP-1559.",
    )
    assert "mev" in cats
    assert "layer2" in cats
