"""
Option spread construction and selection.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta


class SpreadConstructor:
    """Construct option spreads based on strategy rules."""

    def __init__(
        self,
        dte_range: Tuple[int, int] = (30, 45),
        put_short_delta_target: float = 0.20,
        put_short_delta_range: Tuple[float, float] = (0.18, 0.22),
        call_short_delta_target: float = 0.15,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize spread constructor.

        Args:
            dte_range: Acceptable DTE range
            put_short_delta_target: Target delta for short put
            put_short_delta_range: Acceptable delta range for short put
            call_short_delta_target: Target delta for short call (for condors)
            logger: Logger instance
        """
        self.dte_range = dte_range
        self.put_short_delta_target = put_short_delta_target
        self.put_short_delta_range = put_short_delta_range
        self.call_short_delta_target = call_short_delta_target
        self.logger = logger or logging.getLogger(__name__)

    def select_expiration(
        self,
        available_expiries: List[datetime],
        current_date: datetime
    ) -> Optional[datetime]:
        """
        Select expiration date within DTE range.

        Args:
            available_expiries: List of available expiration dates
            current_date: Current date

        Returns:
            Selected expiration date or None
        """
        valid_expiries = []

        for expiry in available_expiries:
            dte = (expiry.date() - current_date.date()).days

            if self.dte_range[0] <= dte <= self.dte_range[1]:
                valid_expiries.append((expiry, dte))

        if not valid_expiries:
            self.logger.warning(f"No expiries in DTE range {self.dte_range}")
            return None

        # Select closest to target (middle of range)
        target_dte = (self.dte_range[0] + self.dte_range[1]) / 2
        selected = min(valid_expiries, key=lambda x: abs(x[1] - target_dte))

        self.logger.info(f"Selected expiry {selected[0].date()} with DTE={selected[1]}")

        return selected[0]

    def find_strike_by_delta(
        self,
        chain: pd.DataFrame,
        option_type: str,
        target_delta: float,
        delta_range: Optional[Tuple[float, float]] = None
    ) -> Optional[float]:
        """
        Find strike closest to target delta.

        Args:
            chain: Option chain DataFrame
            option_type: 'call' or 'put'
            target_delta: Target delta value
            delta_range: Acceptable delta range (optional)

        Returns:
            Strike price or None
        """
        # Filter by option type
        options = chain[chain['type'] == option_type].copy()

        if options.empty:
            self.logger.warning(f"No {option_type} options in chain")
            return None

        # Log chain info for debugging
        self.logger.debug(
            f"Chain has {len(options)} {option_type} options, "
            f"delta range: [{options['delta'].min():.4f}, {options['delta'].max():.4f}]"
        )

        # For puts, delta is negative, so we compare absolute values
        if option_type == 'put':
            options['abs_delta'] = options['delta'].abs()
            target_abs = abs(target_delta)

            self.logger.debug(
                f"Put filter setup: target_delta={target_delta}, target_abs={target_abs}, "
                f"delta_range={delta_range}"
            )

            if delta_range:
                min_delta, max_delta = delta_range
                pre_filter_count = len(options)

                self.logger.debug(
                    f"Filtering for abs_delta between {abs(min_delta):.4f} and {abs(max_delta):.4f}"
                )

                options = options[
                    (options['abs_delta'] >= abs(min_delta)) &
                    (options['abs_delta'] <= abs(max_delta))
                ]
                self.logger.debug(
                    f"After delta filter ({abs(min_delta):.2f}-{abs(max_delta):.2f}): "
                    f"{len(options)}/{pre_filter_count} options remain"
                )

                if len(options) == 0 and pre_filter_count > 0:
                    # Show what deltas were available
                    all_puts = chain[chain['type'] == 'put'].copy()
                    all_puts['abs_delta'] = all_puts['delta'].abs()
                    sample = all_puts.nsmallest(5, 'abs_delta')[['strike', 'delta', 'abs_delta']]
                    self.logger.debug(f"Sample of available deltas:\n{sample}")
        else:  # call
            options['abs_delta'] = options['delta']
            target_abs = target_delta

            if delta_range:
                min_delta, max_delta = delta_range
                pre_filter_count = len(options)
                options = options[
                    (options['abs_delta'] >= min_delta) &
                    (options['abs_delta'] <= max_delta)
                ]
                self.logger.debug(
                    f"After delta filter ({min_delta:.2f}-{max_delta:.2f}): "
                    f"{len(options)}/{pre_filter_count} options remain"
                )

        if options.empty:
            self.logger.warning(
                f"No {option_type} options in delta range "
                f"(target={target_delta:.2f}, range={delta_range})"
            )
            return None

        # Find closest to target
        options['delta_diff'] = (options['abs_delta'] - target_abs).abs()
        best = options.loc[options['delta_diff'].idxmin()]

        self.logger.debug(
            f"Selected {option_type} strike {best['strike']} "
            f"with delta {best['delta']:.4f} (target={target_delta:.4f})"
        )

        return float(best['strike'])

    def construct_put_credit_spread(
        self,
        chain: pd.DataFrame,
        underlying: str,
        width: float,
        min_credit_multiplier: float = 0.30
    ) -> Optional[Dict]:
        """
        Construct put credit spread.

        Args:
            chain: Option chain DataFrame
            underlying: Underlying symbol
            width: Strike width
            min_credit_multiplier: Minimum credit as fraction of width

        Returns:
            Spread dict or None
        """
        # Log chain summary
        puts = chain[chain['type'] == 'put']
        self.logger.debug(
            f"Chain has {len(puts)} puts, delta range: "
            f"[{puts['delta'].min():.4f}, {puts['delta'].max():.4f}]"
        )

        # Find short put strike
        short_strike = self.find_strike_by_delta(
            chain,
            'put',
            self.put_short_delta_target,
            self.put_short_delta_range
        )

        if short_strike is None:
            self.logger.warning(
                f"No short put found with delta target {self.put_short_delta_target} "
                f"(range {self.put_short_delta_range})"
            )
            return None

        # Long put strike
        long_strike = short_strike - width

        self.logger.info(
            f"Selected short put strike={short_strike}, long put strike={long_strike} (width={width})"
        )

        # Get options
        short_put = chain[(chain['strike'] == short_strike) & (chain['type'] == 'put')]
        long_put = chain[(chain['strike'] == long_strike) & (chain['type'] == 'put')]

        if short_put.empty or long_put.empty:
            self.logger.warning(
                f"Could not find options for strikes {short_strike}/{long_strike}. "
                f"Short exists: {not short_put.empty}, Long exists: {not long_put.empty}"
            )
            # Show available strikes near the target
            all_strikes = sorted(chain[chain['type'] == 'put']['strike'].unique())
            nearby = [s for s in all_strikes if abs(s - long_strike) <= 10]
            self.logger.warning(f"Available strikes near {long_strike}: {nearby}")
            return None

        short_data = short_put.iloc[0]
        long_data = long_put.iloc[0]

        # Calculate credit (per contract)
        credit_mid = short_data['mid'] - long_data['mid']
        credit_bid = short_data['bid'] - long_data['ask']  # Conservative fill

        self.logger.info(
            f"Spread pricing: short_mid=${short_data['mid']:.2f}, long_mid=${long_data['mid']:.2f}, "
            f"credit_mid=${credit_mid:.2f}"
        )

        # Check minimum credit
        min_credit = width * min_credit_multiplier

        if credit_mid < min_credit:
            self.logger.warning(
                f"Credit ${credit_mid:.2f} below minimum ${min_credit:.2f} "
                f"(width={width}, mult={min_credit_multiplier}). Skipping spread."
            )
            return None

        self.logger.info(f"Credit check passed: ${credit_mid:.2f} >= ${min_credit:.2f}")

        # Calculate max risk (per contract = per share × 100)
        max_risk_per_share = width - credit_mid
        max_risk_per_contract = max_risk_per_share * 100

        spread = {
            'structure': 'put_credit_spread',
            'underlying': underlying,
            'short_strike': short_strike,
            'long_strike': long_strike,
            'width': width,
            'credit_mid': round(credit_mid, 2),
            'credit_bid': round(credit_bid, 2),
            'max_risk': round(max_risk_per_contract, 2),
            'short_delta': round(short_data['delta'], 4),
            'legs': [
                {
                    'action': 'sell',
                    'type': 'put',
                    'strike': short_strike,
                    'bid': short_data['bid'],
                    'ask': short_data['ask'],
                    'mid': short_data['mid'],
                    'delta': short_data['delta'],
                },
                {
                    'action': 'buy',
                    'type': 'put',
                    'strike': long_strike,
                    'bid': long_data['bid'],
                    'ask': long_data['ask'],
                    'mid': long_data['mid'],
                    'delta': long_data['delta'],
                }
            ]
        }

        return spread

    def construct_iron_condor(
        self,
        chain: pd.DataFrame,
        underlying: str,
        put_width: float,
        call_width: float,
        min_total_credit: float = 1.80
    ) -> Optional[Dict]:
        """
        Construct iron condor.

        Args:
            chain: Option chain DataFrame
            underlying: Underlying symbol
            put_width: Put spread width
            call_width: Call spread width
            min_total_credit: Minimum total credit

        Returns:
            Condor dict or None
        """
        # Put side (same as put credit spread)
        short_put_strike = self.find_strike_by_delta(
            chain,
            'put',
            self.put_short_delta_target,
            self.put_short_delta_range
        )

        if short_put_strike is None:
            return None

        long_put_strike = short_put_strike - put_width

        # Call side
        short_call_strike = self.find_strike_by_delta(
            chain,
            'call',
            self.call_short_delta_target,
            None  # No strict range for call
        )

        if short_call_strike is None:
            return None

        long_call_strike = short_call_strike + call_width

        # Get all options
        short_put = chain[(chain['strike'] == short_put_strike) & (chain['type'] == 'put')]
        long_put = chain[(chain['strike'] == long_put_strike) & (chain['type'] == 'put')]
        short_call = chain[(chain['strike'] == short_call_strike) & (chain['type'] == 'call')]
        long_call = chain[(chain['strike'] == long_call_strike) & (chain['type'] == 'call')]

        if any(df.empty for df in [short_put, long_put, short_call, long_call]):
            self.logger.warning("Could not find all condor legs")
            return None

        sp = short_put.iloc[0]
        lp = long_put.iloc[0]
        sc = short_call.iloc[0]
        lc = long_call.iloc[0]

        # Calculate total credit
        put_credit = sp['mid'] - lp['mid']
        call_credit = sc['mid'] - lc['mid']
        total_credit_mid = put_credit + call_credit

        # Check minimum credit
        if total_credit_mid < min_total_credit:
            self.logger.warning(
                f"Total credit {total_credit_mid:.2f} below minimum {min_total_credit:.2f}"
            )
            return None

        # Max risk is the wider wing minus credit
        max_risk_put = put_width - put_credit
        max_risk_call = call_width - call_credit
        max_risk = max(max_risk_put, max_risk_call)

        condor = {
            'structure': 'iron_condor',
            'underlying': underlying,
            'put_short_strike': short_put_strike,
            'put_long_strike': long_put_strike,
            'call_short_strike': short_call_strike,
            'call_long_strike': long_call_strike,
            'put_width': put_width,
            'call_width': call_width,
            'total_credit_mid': round(total_credit_mid, 2),
            'max_risk': round(max_risk, 2),
            'put_delta': round(sp['delta'], 4),
            'call_delta': round(sc['delta'], 4),
            'legs': [
                {
                    'action': 'sell',
                    'type': 'put',
                    'strike': short_put_strike,
                    'bid': sp['bid'],
                    'ask': sp['ask'],
                    'mid': sp['mid'],
                    'delta': sp['delta'],
                },
                {
                    'action': 'buy',
                    'type': 'put',
                    'strike': long_put_strike,
                    'bid': lp['bid'],
                    'ask': lp['ask'],
                    'mid': lp['mid'],
                    'delta': lp['delta'],
                },
                {
                    'action': 'sell',
                    'type': 'call',
                    'strike': short_call_strike,
                    'bid': sc['bid'],
                    'ask': sc['ask'],
                    'mid': sc['mid'],
                    'delta': sc['delta'],
                },
                {
                    'action': 'buy',
                    'type': 'call',
                    'strike': long_call_strike,
                    'bid': lc['bid'],
                    'ask': lc['ask'],
                    'mid': lc['mid'],
                    'delta': lc['delta'],
                }
            ]
        }

        return condor

    def construct_spread(
        self,
        structure: str,
        chain: pd.DataFrame,
        underlying: str,
        config: Dict
    ) -> Optional[Dict]:
        """
        Construct spread based on structure type.

        Args:
            structure: 'put_credit_spread' or 'iron_condor'
            chain: Option chain DataFrame
            underlying: Underlying symbol
            config: Configuration dict with structure-specific params

        Returns:
            Spread dict or None
        """
        if structure == 'put_credit_spread':
            return self.construct_put_credit_spread(
                chain,
                underlying,
                width=config.get('width', 5.0),
                min_credit_multiplier=config.get('min_credit_multiplier', 0.30)
            )

        elif structure == 'iron_condor':
            return self.construct_iron_condor(
                chain,
                underlying,
                put_width=config.get('put_width', 5.0),
                call_width=config.get('call_width', 5.0),
                min_total_credit=config.get('min_total_credit', 1.80)
            )

        else:
            self.logger.error(f"Unknown structure: {structure}")
            return None
