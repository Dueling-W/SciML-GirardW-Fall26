import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # CPU only

import pickle

import jax
import jax.nn as jnn
import jax.numpy as jnp
from flax import nnx

jax.config.update("jax_enable_x64", True)

DT = 0.01 

# same architecture as the jupyter notebook
class ThreeLayerMLP(nnx.Module):
    def __init__(self, width, rngs):
        self.d1 = nnx.Linear(2, width, rngs=rngs)
        self.d2 = nnx.Linear(width, width, rngs=rngs)  # second hidden layer
        self.d3 = nnx.Linear(width, 1, rngs=rngs)

    def __call__(self, x):
        x = self.d1(x)
        x = jnn.tanh(x)
        x = self.d2(x)
        x = jnn.tanh(x)
        x = self.d3(x)
        return x.squeeze(-1)


def load_model():
    # load the model in using split() and join()
    
    blank_model = ThreeLayerMLP(width=64, rngs=nnx.Rngs(0))
    graphdef, _ = nnx.split(blank_model, nnx.Param)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(script_dir, "hnn_params.pkl"), "rb") as f: # load this specific file
        saved_state = pickle.load(f)

    saved_state = jax.tree_util.tree_map(jnp.asarray, saved_state)
    return nnx.merge(graphdef, saved_state)


def integrate(model, q0, p0, T):
    # same steps as in the main jupyter notebook

    def f(state):
        # qdot = dH/dp, pdot = -dH/dq
        dH = jax.grad(lambda s: model(s).squeeze())(state)
        return jnp.array([dH[1], -dH[0]])

    def rk4(state, dt):
        k1 = f(state)
        k2 = f(state + 0.5 * dt * k1)
        k3 = f(state + 0.5 * dt * k2)
        k4 = f(state + dt * k3)
        return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    n_steps = int(T // DT)
    remainder = T - n_steps * DT

    state = jnp.array([q0, p0], dtype=jnp.float64)
    if n_steps > 0:
        state, _ = jax.lax.scan(lambda s, _: (rk4(s, DT), None), state, None, length=n_steps)
    if remainder > 1e-12:
        state = rk4(state, remainder)  # final partial step so we land exactly on T
    return state


def main():
    # assumes base python/in cwd 
    # may have to paste absolute python path for anaconda environment (if using)

    if len(sys.argv) != 4:
        print("usage: python run_my_model.py q0 p0 T_final", file=sys.stderr)
        sys.exit(1)

    q0, p0, T = (float(a) for a in sys.argv[1:4])
    if T < 0:
        print("T_final must be >= 0", file=sys.stderr)
        sys.exit(1)

    model = load_model()
    q, p = integrate(model, q0, p0, T)
    print(f"{float(q):.6f} {float(p):.6f}")


if __name__ == "__main__":
    main()
