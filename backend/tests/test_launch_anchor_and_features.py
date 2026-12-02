"""
Unit tests for launch-anchored windowing, DEX liquidity anchor selection,
balance reconstruction across pre-LP mints, and feature extraction.
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

# Allow running tests in minimal environments without third-party packages.
if "requests" not in sys.modules:
    req_stub = types.ModuleType("requests")
    req_stub.RequestException = Exception
    req_stub.get = lambda *a, **kw: None
    sys.modules["requests"] = req_stub

if "dotenv" not in sys.modules:
    dotenv_stub = types.ModuleType("dotenv")
    dotenv_stub.load_dotenv = lambda *a, **kw: None
    sys.modules["dotenv"] = dotenv_stub

from data import dex_features, mock_data, token_collector
from features import feature_extractor


TOKEN_ADDR = "0x1111111111111111111111111111111111111111"
DEPLOYER_ADDR = "0x2222222222222222222222222222222222222222"
BUYER_ADDR = "0x3333333333333333333333333333333333333333"
PAIR_WETH = "0x4444444444444444444444444444444444444444"
PAIR_DUST = "0x5555555555555555555555555555555555555555"
WETH_ADDR = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"
RAND_QUOTE = "0x6666666666666666666666666666666666666666"


def _topic_addr(addr: str) -> str:
    return "0x" + addr.lower().removeprefix("0x").zfill(64)


def _pair_created_log(token0: str, token1: str, pair: str, block_num: int) -> dict:
    return {
        "topics": [dex_features.PAIR_CREATED_TOPIC, _topic_addr(token0), _topic_addr(token1)],
        "data": _topic_addr(pair) + "0" * 64,
        "blockNumber": hex(block_num),
    }


class TestLaunchAnchorAndFeatures(unittest.TestCase):
    def test_pre_lp_mint_does_not_cause_negative_balance(self):
        deploy_ts = 1_700_000_000
        anchor_ts = deploy_ts + 3 * 3600  # 3 hours delay before LP launch
        cutoff_ts = anchor_ts + 6 * 3600

        transfers = [
            # Pre-LP mint at deployment: 0x0 -> deployer (1,000,000 tokens)
            {
                "hash": "0xmint",
                "logIndex": "0",
                "timeStamp": str(deploy_ts),
                "from": feature_extractor.ZERO_ADDRESS,
                "to": DEPLOYER_ADDR,
                "value": "1000000",
            },
            # Active window transfer at anchor + 10 min: deployer -> pair/buyer (400,000)
            {
                "hash": "0xtx1",
                "logIndex": "0",
                "timeStamp": str(anchor_ts + 600),
                "from": DEPLOYER_ADDR,
                "to": BUYER_ADDR,
                "value": "400000",
            },
            # Active window transfer at anchor + 2 hours: buyer -> deployer (100,000)
            {
                "hash": "0xtx2",
                "logIndex": "0",
                "timeStamp": str(anchor_ts + 7200),
                "from": BUYER_ADDR,
                "to": DEPLOYER_ADDR,
                "value": "100000",
            },
        ]

        abi = [
            {"type": "function", "name": "transfer"},
            {"type": "function", "name": "setBlacklist"},
            {"type": "function", "name": "setFeePercent"},
        ]

        features = feature_extractor.extract_features_from_etherscan(
            token_address=TOKEN_ADDR,
            token_transfers=transfers,
            normal_transactions=[],
            contract_creation=None,
            deployer_transactions=[{"timeStamp": str(anchor_ts + 60)}],
            contract_abi=abi,
            early_hours=6.0,
            deployment_timestamp=deploy_ts,
            analysis_timestamp=cutoff_ts,
            anchor_timestamp=anchor_ts,
            anchor_type="uniswap_v2_mint",
            deployer_pre_tx_count=12,
            dex_metrics={
                "dex_pair_found": 1.0,
                "lp_mint_count": 1,
                "lp_burn_count": 1,
                "liquidity_removed_ratio": 0.75,
                "net_liquidity_retained_ratio": 0.25,
                "liquidity_removal_velocity": 12.5,
            },
        )

        self.assertEqual(features["holder_balance_status"], "ok")
        self.assertEqual(features["num_transfers"], 2.0)  # excludes pre-LP mint
        self.assertEqual(features["transfers_first_hour"], 1.0)
        self.assertEqual(features["early_transfer_ratio"], 0.5)
        self.assertEqual(features["num_unique_holders"], 2.0)  # deployer=700k, buyer=300k
        self.assertAlmostEqual(features["holder_concentration"], 0.7)
        self.assertAlmostEqual(features["deploy_to_launch_delay_hours"], 3.0)
        self.assertEqual(features["deployer_pre_tx_count"], 12.0)
        self.assertEqual(features["is_contract_verified"], 1.0)
        self.assertEqual(features["mint_flag"], 0.0)
        self.assertEqual(features["blacklist_flag"], 1.0)
        self.assertEqual(features["tax_modify_flag"], 1.0)
        self.assertEqual(features["net_liquidity_retained_ratio"], 0.25)

    def test_prefers_weth_quote_pair_for_first_liquidity_anchor(self):
        dust_log = _pair_created_log(TOKEN_ADDR, RAND_QUOTE, PAIR_DUST, 16_000_010)
        weth_log = _pair_created_log(TOKEN_ADDR, WETH_ADDR, PAIR_WETH, 16_000_050)

        def fake_get_logs(address, from_block, to_block, topic0, topic1=None, topic2=None, **kw):
            if address == dex_features.UNISWAP_V2_FACTORY and topic1:
                return [dust_log, weth_log]
            if address == PAIR_WETH and topic0 == dex_features.MINT_TOPIC:
                return [{"blockNumber": hex(16_000_060), "timeStamp": hex(1_700_005_000)}]
            if address == PAIR_DUST and topic0 == dex_features.MINT_TOPIC:
                return [{"blockNumber": hex(16_000_011), "timeStamp": hex(1_700_001_000)}]
            return []

        with mock.patch("data.etherscan.get_logs", side_effect=fake_get_logs):
            event = dex_features.find_first_uniswap_v2_liquidity_event(
                TOKEN_ADDR, deployment_block=16_000_000
            )

        self.assertIsNotNone(event)
        self.assertEqual(event["pair"], PAIR_WETH)
        self.assertEqual(event["timestamp"], 1_700_005_000)

    def test_anchor_fallback_to_first_non_mint_transfer(self):
        with mock.patch("data.token_collector.find_first_uniswap_v2_liquidity_event", return_value=None), \
             mock.patch(
                 "data.etherscan.get_first_token_transfers",
                 return_value=[
                     {"from": feature_extractor.ZERO_ADDRESS, "timeStamp": "1700000100", "blockNumber": "16000001"},
                     {"from": DEPLOYER_ADDR, "timeStamp": "1700003600", "blockNumber": "16000300"},
                 ],
             ):
            ts, blk, kind = token_collector._resolve_launch_anchor(
                TOKEN_ADDR, deployment_timestamp=1_700_000_000, deployment_block=16_000_000
            )

        self.assertEqual((ts, blk, kind), (1_700_003_600, 16_000_300, "first_transfer"))

    def test_mock_data_covers_all_feature_columns(self):
        sample = mock_data.generate_mock_token_data(TOKEN_ADDR, label=1, early_hours=6.0)
        extracted = feature_extractor.extract_features_from_mock(sample)
        vec = feature_extractor.build_feature_vector(extracted)
        self.assertEqual(len(vec), len(feature_extractor.FEATURE_COLUMNS))
        for col in feature_extractor.FEATURE_COLUMNS:
            self.assertIn(col, extracted)


if __name__ == "__main__":
    unittest.main()
