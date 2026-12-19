package gorgonia

import (
	"fmt"
	"hash"
	"math/rand"
	"testing"

	"github.com/chewxy/hm"
	"github.com/stretchr/testify/require"
	"gorgonia.org/tensor"
)

// mixOp is a NewResultDoer: out[i] = a[i]/2 + b[i]/4 + by.
type mixOp struct {
	by    float32
	given *int // counts the results it had memory for
}

func (o mixOp) Arity() int { return 2 }
func (o mixOp) Type() hm.Type {
	a := hm.TypeVariable('a')
	return hm.NewFnType(a, a, a)
}
func (o mixOp) InferShape(in ...DimSizer) (tensor.Shape, error) {
	return in[0].(tensor.Shape).Clone(), nil
}
func (o mixOp) Do(in ...Value) (Value, error) { return o.UsePreallocDo(nil, in...) }
func (o mixOp) UsePreallocDo(p Value, in ...Value) (Value, error) {
	out, ok := p.(*tensor.Dense)
	if ok {
		*o.given++
	} else {
		out = tensor.New(tensor.WithShape(in[0].Shape().Clone()...), tensor.Of(tensor.Float32))
	}
	a, b := in[0].(*tensor.Dense).Float32s(), in[1].(*tensor.Dense).Float32s()
	for i := range out.Float32s() {
		out.Float32s()[i] = a[i]/2 + b[i]/4 + o.by
	}
	return out, nil
}
func (o mixOp) ResultIsNew()          {}
func (o mixOp) ReturnsPtr() bool      { return false }
func (o mixOp) CallsExtern() bool     { return false }
func (o mixOp) OverwritesInput() int  { return -1 }
func (o mixOp) WriteHash(h hash.Hash) { fmt.Fprint(h, o.String()) }
func (o mixOp) Hashcode() uint32      { return simpleHash(o) }
func (o mixOp) String() string        { return fmt.Sprintf("mix %v", o.by) }

// randomGraph mixes ops that write to memory they are given with ones that return
// their input under another shape.
func randomGraph(seed int64, given *int) (g *ExprGraph, inputs []*tensor.Dense, nodes, keep Nodes) {
	r := rand.New(rand.NewSource(seed))
	g = NewGraph()
	for i := 0; i < 2; i++ {
		x := tensor.New(tensor.WithShape(4, 6), tensor.Of(tensor.Float32))
		inputs = append(inputs, x)
		nodes = append(nodes, NewMatrix(g, tensor.Float32, WithShape(4, 6), WithName(fmt.Sprint("x", i)), WithValue(x)))
	}
	for i := 0; i < 5+r.Intn(20); i++ {
		// Mostly recent nodes, so that the graph gets deep and memory free.
		pick := func() *Node {
			if r.Intn(3) == 0 {
				return nodes[r.Intn(len(nodes))]
			}
			return nodes[len(nodes)-1-r.Intn(2)]
		}
		a := pick()
		var n *Node
		switch r.Intn(8) {
		case 0:
			n = Must(Sigmoid(a))
		case 1:
			n = Must(Add(a, Must(Reshape(pick(), a.Shape()))))
		case 2, 3:
			n = Must(Reshape(a, tensor.Shape{a.Shape()[1], a.Shape()[0]}))
			if a.Shape()[0] == a.Shape()[1] {
				continue
			}
		default:
			b := pick()
			if !b.Shape().Eq(a.Shape()) {
				b = Must(Reshape(b, a.Shape()))
			}
			n = Must(ApplyOp(mixOp{by: float32(r.Intn(3)), given: given}, a, b))
		}
		nodes = append(nodes, n)
	}
	for _, n := range nodes[2:] {
		if r.Intn(12) == 0 || g.To(n.ID()).Len() == 0 {
			keep = append(keep, n)
		}
	}
	return g, inputs, nodes, keep
}

// TestMemoryReuse compares runs with and without reuse of memory, and checks every
// read and write of those with.
func TestMemoryReuse(t *testing.T) {
	var given, ops int
	for seed := int64(0); seed < 3000; seed++ {
		var ignore int
		g, in, _, keep := randomGraph(seed, &given)
		plainG, plainIn, _, plainKeep := randomGraph(seed, &ignore)
		opts := []VMOpt{WithMemoryReuse(keep...)}
		if seed%3 == 0 {
			opts = append(opts, WithResultReuse())
		}
		m, plain := NewTapeMachine(g, opts...), NewTapeMachine(plainG)
		for _, instr := range m.p.instructions {
			if op, ok := instr.(*execOp); ok {
				if _, ok := op.op.(mixOp); ok {
					ops++
				}
			}
		}
		check := memoryChecker{}
		r := rand.New(rand.NewSource(seed))
		for run := 0; run < 3; run++ {
			for i := range in {
				check.inputChanged(in[i])
				for j := range in[i].Float32s() {
					v := r.Float32()
					in[i].Float32s()[j], plainIn[i].Float32s()[j] = v, v
				}
			}
			m.Reset()
			plain.Reset()
			require.NoError(t, check.run(m), "graph %d, run %d", seed, run)
			require.NoError(t, plain.RunAll())
			for i := range keep {
				require.Equal(t, plainKeep[i].Value().Data(), keep[i].Value().Data(), "graph %d, run %d, node %v", seed, run, keep[i])
			}
		}
	}
	require.Greater(t, given, ops, "in each of 3 runs many results should go to memory that is there already")
}

// mixInPlace is a mixOp that can write its result to its first input.
type mixInPlace struct{ mixOp }

func (o mixInPlace) UnsafeDo(in ...Value) (Value, error) {
	return o.mixOp.UsePreallocDo(in[0], in...)
}

// TestMemoryReuseInPlace has an op that overwrites its input. The compiler only lets
// one do that for a let statement, so the program is edited.
func TestMemoryReuseInPlace(t *testing.T) {
	var given int
	g := NewGraph()
	x := NewMatrix(g, tensor.Float32, WithShape(4, 6), WithName("x"), WithInit(RangedFrom(0)))
	a := Must(ApplyOp(mixOp{by: 1, given: &given}, x, x))
	b := Must(ApplyOp(mixInPlace{mixOp{by: 2, given: &given}}, a, x))
	c := Must(ApplyOp(mixOp{by: 3, given: &given}, x, x)) // must not go to the memory of a
	d := Must(ApplyOp(mixOp{by: 4, given: &given}, c, x))
	e := Must(ApplyOp(mixOp{by: 5, given: &given}, b, d))

	m := NewTapeMachine(g, WithMemoryReuse(e))
	from, to := m.locMap[b], m.locMap[a]
	for _, instr := range m.p.instructions {
		op, ok := instr.(*execOp)
		if !ok {
			continue
		}
		if op.id == b.ID() {
			op.writeTo, op.useUnsafe = to, true
		}
		for i, r := range op.readFrom {
			if r == from {
				op.readFrom[i] = to
			}
		}
	}
	m.locMap[b] = to
	m.memory = m.planMemory()

	check := memoryChecker{}
	require.NoError(t, check.run(m))
	for i, v := range x.Value().Data().([]float32) {
		vb := (v/2+v/4+1)/2 + v/4 + 2
		vd := (v/2+v/4+3)/2 + v/4 + 4
		require.Equal(t, vb/2+vd/4+5, e.Value().Data().([]float32)[i])
	}
}
