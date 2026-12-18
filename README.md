# Event-Driven Market Microstructure Simulator

Agent-based limit order book simulator driven by self-exciting Hawkes order arrivals, studying Avellaneda-Stoikov optimal market making vs. naive symmetric quoting under toxic informed order flow.

## Key Modules
- `src/microstructure_sim/hawkes.py`: Ogata's thinning algorithm for exponential Hawkes process $\lambda(t) = \mu + \sum \alpha e^{-\beta (t - t_i)}$.
- `src/microstructure_sim/agents.py`: `AvellanedaStoikovMM` (inventory-skewed reservation price + optimal spread) and `NaiveMarketMaker` baseline.
- `src/microstructure_sim/engine.py`: Discrete-event simulator combining Noise, Momentum, and Informed (toxic) flow with PnL, inventory variance, and adverse-selection attribution.

## Quickstart
```bash
pip install -r requirements.txt
python tests/test_microstructure_sim.py
python run_simulation.py
```
