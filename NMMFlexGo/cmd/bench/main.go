// Command bench times the Go version for ../benchmarks/run.py.
//
// Usage: bench FOLDER REPEATS THREADS
package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"time"

	nmmflex "github.com/crhisto/NMMFlex/NMMFlexGo"
)

func main() {
	log.SetFlags(0)
	if len(os.Args) != 4 {
		log.Fatal("usage: bench FOLDER REPEATS THREADS")
	}
	folder := os.Args[1]
	repeats, err := strconv.Atoi(os.Args[2])
	check(err)

	var i, j, n, m, k int
	opts := nmmflex.DefaultOptions()
	opts.DeltaThreshold = 1e-300
	opts.Threads, err = strconv.Atoi(os.Args[3])
	check(err)
	text, err := os.ReadFile(filepath.Join(folder, "problem.txt"))
	check(err)
	_, err = fmt.Sscan(string(text), &i, &j, &n, &m, &k, &opts.Alpha, &opts.Beta, &opts.MaxIterations)
	check(err)

	x := read(folder, "x", i, j)
	y, z := read(folder, "y", n, j), read(folder, "z", i, m)
	opts.InitialW, opts.InitialH = read(folder, "w", i, k), read(folder, "h", k, j)
	opts.InitialA, opts.InitialB = read(folder, "a", n, k), read(folder, "b", k, m)

	var result *nmmflex.Result
	for repeat := 0; repeat <= repeats; repeat++ { // the first run only warms up
		start := time.Now()
		result, err = nmmflex.Deconvolve(x, y, z, k, opts)
		check(err)
		if repeat > 0 {
			fmt.Println("seconds", time.Since(start).Seconds())
		}
	}
	var out []byte
	for _, v := range result.H.Data {
		out = binary.LittleEndian.AppendUint64(out, math.Float64bits(v))
	}
	check(os.WriteFile(filepath.Join(folder, "result_h.bin"), out, 0o644))
}

// read returns nil when the problem does not have the matrix.
func read(folder, name string, rows, cols int) *nmmflex.Matrix {
	raw, err := os.ReadFile(filepath.Join(folder, name+".bin"))
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	check(err)
	matrix := nmmflex.NewMatrix(rows, cols)
	for i := range matrix.Data {
		matrix.Data[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[8*i:]))
	}
	return matrix
}

func check(err error) {
	if err != nil {
		log.Fatal(err)
	}
}
