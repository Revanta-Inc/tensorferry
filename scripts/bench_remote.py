import argparse
import concurrent.futures as cf
import time

import obstore
from obstore.store import from_url

import tensorferry as tf


def ceiling(url, workers, chunk):
    parent, _, name = url.rpartition("/")
    store = from_url(parent)
    size = obstore.head(store, name)["size"]

    def get(start):
        return len(obstore.get_range(store, name, start=start, end=min(start + chunk, size)))

    start = time.perf_counter()
    with cf.ThreadPoolExecutor(workers) as pool:
        got = sum(pool.map(get, range(0, size, chunk)))
    assert got == size
    return size, time.perf_counter() - start


def sweep(url, workers, chunks):
    size = tf.index(url, cache=False).nbytes
    for w in workers:
        for c in chunks:
            loader = tf.StreamingLoader(workers=w, chunk_bytes=c << 20)
            start = time.perf_counter()
            tf.load_arrays(url, loader=loader, cache=False).result()
            dt = time.perf_counter() - start
            print(
                f"SWEEP workers={w:3d} chunk={c:3d}MiB  {dt:6.2f} s  {size / dt / 1e9:5.2f} GB/s",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["ceiling", "sweep"])
    parser.add_argument("url")
    parser.add_argument("--workers", default="16")
    parser.add_argument("--chunk-mib", default="32")
    args = parser.parse_args()
    workers = [int(w) for w in args.workers.split(",")]
    chunks = [int(c) for c in args.chunk_mib.split(",")]
    if args.what == "ceiling":
        for w in workers:
            for c in chunks:
                size, dt = ceiling(args.url, w, c << 20)
                print(
                    f"CEILING workers={w:3d} chunk={c:3d}MiB  {dt:6.2f} s  {size / dt / 1e9:5.2f} GB/s",
                    flush=True,
                )
    else:
        sweep(args.url, workers, chunks)


if __name__ == "__main__":
    main()
