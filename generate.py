"""Write a local C++ scoring kernel from numeric LightGBM tree dumps."""
import math
from pathlib import Path
import sys


def generate(models, dest):
    with dest.open('w') as output:
        def line(x):
            print(x, file=output)
        line(f'constexpr size_t RUNS={len(models)};')
        calls = []
        for run, path in enumerate(models):
            with Path(path).open() as inp:
                rounds = int(next(inp))
                for tree in range(rounds):
                    size = int(next(inp))
                    rows = []
                    for i in range(size):
                        f, low, high, val = next(inp).split()
                        rows.append((int(f), int(low), int(high), float(val)))

                    def expression(i):
                        f, a, b, value = rows[i]
                        assert math.isfinite(value)
                        if f == -1:
                            return repr(value)
                        assert 0 <= f < 121 and i < a < b < size
                        return (f'(x[{f}]<={value!r}?'
                                + expression(a) + ':' + expression(b) + ')')

                    if tree % 8 == 0:
                        fn = f'group_{run}_{tree}'
                        calls.append(f'  {fn}(rows, out, n);')
                        line(f'static __attribute__((noinline)) void {fn}'
                             '(const Row *rows, double *out, size_t n) {')
                        line('  for (size_t j=0;j<n;++j) {')
                        line('    const float *x=rows[j].values;')
                        line(f'    double z=out[j*RUNS+{run}];')
                    line('    z += '+expression(0)+';')
                    if tree%8 == 7 or tree == rounds-1:
                        line(f'    out[j*RUNS+{run}]=z;')
                        line('  }\n}')
        line('static void predict(const Row *rows, double *out, size_t n) {')
        line('  std::fill(out, out+n*RUNS, 0.);')
        for call in calls:
            line(call)
        line('}')


if __name__ == '__main__':
    generate(sys.argv[1:], Path('work/forest.inc'))
