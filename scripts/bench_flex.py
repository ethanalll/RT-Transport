"""Compare training forward + backward on identical resident synthetic data."""
import argparse
import statistics
import time
from pathlib import Path

import torch

from rt import DEFAULT_FK_SLOTS
from rt.experiment import batch_for, build_model, dataset, read_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--fk-slots", type=int, default=DEFAULT_FK_SLOTS)
    parser.add_argument(
        "--compile", action=argparse.BooleanOptionalAction, default=True,
        help="Compile both outer models (default on)",
    )
    args = parser.parse_args()
    print(torch.cuda.get_device_name(), torch.__version__, args)
    torch.manual_seed(0)
    tasks = read_json(args.corpus / "corpus.json")["tasks"]
    data = dataset(args.corpus, tasks, "train", vars(args), shuffle_seed=0)
    model = build_model(torch.device("cuda"), args)
    forward = torch.compile(model, dynamic=False) if args.compile else model
    batch = batch_for(model, data[0])
    print("valid fraction", (~batch["is_padding"]).float().mean().item())

    def step():
        model.zero_grad(set_to_none=True)
        loss, _ = forward(batch)
        loss.backward()
        return loss.detach()

    times = {False: [], True: []}
    for flex in (False, True, True, False):
        model.use_flex = flex
        print("warming up", "flex" if flex else "chunked", flush=True)
        for _ in range(2):
            loss = step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(5):
            start = time.perf_counter()
            loss = step()
            torch.cuda.synchronize()
            times[flex].append(1000 * (time.perf_counter() - start))
        peak = torch.cuda.max_memory_allocated() / 2**30
        grad = torch.cat([
            p.grad.flatten() for p in model.parameters() if p.grad is not None
        ]).float()
        print("flex", flex, "loss", loss.item(), "ms", times[flex][-5:],
              "GiB", peak)
        if not flex:
            reference = grad
            baseline = loss
        else:
            cosine = torch.nn.functional.cosine_similarity(grad, reference, dim=0).item()
            print("gradient cosine", cosine)
            torch.testing.assert_close(loss, baseline, atol=0.005, rtol=0.01)
            if not cosine > 0.99:
                raise RuntimeError("Gradient parity check failed")
        del grad
    old, new = (statistics.median(times[k]) for k in (False, True))
    print(f"chunked {old:.2f} ms, flex {new:.2f} ms, speedup {old/new:.3f}x")


if __name__ == "__main__":
    main()
