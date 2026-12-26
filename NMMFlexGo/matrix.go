package nmmflex

import "fmt"

// Matrix is a dense matrix stored row by row.
type Matrix struct {
	Rows, Cols int
	Data       []float64
}

// NewMatrix returns a rows x cols matrix of zeros.
func NewMatrix(rows, cols int) *Matrix {
	return &Matrix{Rows: rows, Cols: cols, Data: make([]float64, rows*cols)}
}

// FromRows copies a slice of equally long rows into a Matrix.
func FromRows(rows [][]float64) (*Matrix, error) {
	if len(rows) == 0 || len(rows[0]) == 0 {
		return nil, fmt.Errorf("nmmflex: a matrix needs at least one row and one column")
	}
	m := NewMatrix(len(rows), len(rows[0]))
	for i, row := range rows {
		if len(row) != m.Cols {
			return nil, fmt.Errorf("nmmflex: row %d has %d values, expected %d", i, len(row), m.Cols)
		}
		copy(m.Row(i), row)
	}
	return m, nil
}

// At returns the value at row i and column j.
func (m *Matrix) At(i, j int) float64 { return m.Data[i*m.Cols+j] }

// Set changes the value at row i and column j.
func (m *Matrix) Set(i, j int, value float64) { m.Data[i*m.Cols+j] = value }

// Row returns row i. Changing the slice changes the matrix.
func (m *Matrix) Row(i int) []float64 { return m.Data[i*m.Cols : (i+1)*m.Cols] }

// Clone returns an independent copy.
func (m *Matrix) Clone() *Matrix {
	c := NewMatrix(m.Rows, m.Cols)
	copy(c.Data, m.Data)
	return c
}

func (m *Matrix) mul(other *Matrix) *Matrix {
	out := NewMatrix(m.Rows, other.Cols)
	for i := 0; i < m.Rows; i++ {
		row := out.Row(i)
		for k, v := range m.Row(i) {
			addScaled(row, other.Row(k), v)
		}
	}
	return out
}

func (m *Matrix) rowSums() []float64 {
	sums := make([]float64, m.Rows)
	for i := range sums {
		for _, v := range m.Row(i) {
			sums[i] += v
		}
	}
	return sums
}

func (m *Matrix) colSums() []float64 {
	sums := make([]float64, m.Cols)
	for i := 0; i < m.Rows; i++ {
		addScaled(sums, m.Row(i), 1)
	}
	return sums
}

// addScaled computes dst += scale * src.
func addScaled(dst, src []float64, scale float64) {
	dst = dst[:len(src)]
	for j, v := range src {
		dst[j] += scale * v
	}
}
