package gorgonia

import (
	"reflect"

	"gorgonia.org/tensor"
)

// NewResultDoer is an op whose result never shares memory with its inputs.
//
// Its UsePreallocDo may write the result to prealloc, whatever that holds, if it
// has the right shape and type. It must not keep prealloc or an input for later.
type NewResultDoer interface {
	UsePreallocDoer

	// ResultIsNew does nothing. It only marks the op.
	ResultIsNew()
}

// WithMemoryReuse lets a *tapeMachine use the same memory for the results of
// several ops, in one run and in the next, once nothing reads them any more. This
// applies to ops that are a NewResultDoer.
//
// keep are the nodes whose Value is wanted after a run. Their memory is not used
// again, not even by later runs, unless there is a WithResultReuse. The Value of any
// other node is undefined.
func WithMemoryReuse(keep ...*Node) VMOpt {
	return func(m VM) {
		if t, ok := m.(*tapeMachine); ok {
			t.reuse, t.keep = true, keep
		}
	}
}

// WithResultReuse lets a run write to the memory of the results of the one before,
// those given to WithMemoryReuse. Whoever wants them for longer has to copy them.
func WithResultReuse() VMOpt {
	return func(m VM) {
		if t, ok := m.(*tapeMachine); ok {
			t.reuseResults = true
		}
	}
}

// planMemory returns, for every instruction, a value to write its result to, or
// nil if it has to find memory by itself.
func (m *tapeMachine) planMemory() []Value {
	instrs := m.p.instructions
	const never = int(^uint(0) >> 1)

	// Which results, by their instruction, a register can share memory with, now
	// and at any time.
	holds, held := map[register][]int{}, map[register][]int{}
	// The last instruction that reads the memory of a result.
	last := make([]int, len(instrs))
	for i, instr := range instrs {
		last[i] = i
		var from []int
		for _, r := range instr.reads() {
			from = append(from, holds[r]...)
		}
		var until int
		switch instr := instr.(type) {
		case *execOp:
			until = i
			if _, ok := instr.op.(NewResultDoer); ok && !instr.useUnsafe && !instr.preAllocated {
				from = []int{i}
			}
			// Every other op might return an input, or part of one.
		case loadArg, alloc:
			from = nil
		case free, flushInstr:
			continue
		default:
			until = never // it passes the value on to somewhere else
		}
		for _, r := range instr.reads() {
			for _, p := range holds[r] {
				if last[p] < until {
					last[p] = until
				}
			}
		}
		if w := instr.writes(); w.id >= 0 {
			holds[w] = from
			held[w] = append(held[w], from...)
		}
	}
	for _, n := range m.keep {
		r, ok := m.locMap[n]
		if !ok {
			return nil
		}
		for _, p := range held[r] {
			if last[p] == never {
				continue
			}
			if last[p] = never; m.reuseResults {
				last[p] = len(instrs) // the end of the run
			}
		}
	}

	// Hand out blocks of memory in the order of the instructions.
	type block struct {
		dt    tensor.Dtype
		size  int
		until int
	}
	var blocks []*block
	use := make([]*block, len(instrs))
	shapes := make([]tensor.Shape, len(instrs))
	for i, instr := range instrs {
		op, ok := instr.(*execOp)
		if !ok || last[i] == never || op.writeTo.device != CPU || op.useUnsafe || op.preAllocated {
			continue
		}
		if _, ok := op.op.(NewResultDoer); !ok {
			continue
		}
		n, ok := m.p.g.Node(op.id).(*Node)
		if !ok {
			continue
		}
		dt, err := dtypeOf(n.t)
		size := n.shape.TotalSize()
		if err != nil || len(n.shape) == 0 || size <= 0 {
			continue
		}
		// The smallest block that is large enough, or else the largest. Of equal
		// ones the last to be used, which is most likely still in a cache.
		var best *block
		for _, b := range blocks {
			if b.dt != dt || b.until >= i {
				continue
			}
			switch {
			case best == nil:
				best = b
			case b.size == best.size:
				if b.until > best.until {
					best = b
				}
			case best.size < size:
				if b.size > best.size {
					best = b
				}
			case b.size >= size && b.size < best.size:
				best = b
			}
		}
		if best == nil {
			best = &block{dt: dt}
			blocks = append(blocks, best)
		}
		if best.size < size {
			best.size = size
		}
		best.until = last[i]
		use[i], shapes[i] = best, n.shape
	}

	memory := make(map[*block]reflect.Value, len(blocks))
	for _, b := range blocks {
		memory[b] = reflect.MakeSlice(reflect.SliceOf(b.dt.Type), b.size, b.size)
	}
	values := make([]Value, len(instrs))
	for i, b := range use {
		if b != nil {
			n := shapes[i].TotalSize()
			values[i] = tensor.New(tensor.WithShape(shapes[i].Clone()...), tensor.WithBacking(memory[b].Slice3(0, n, n).Interface()))
		}
	}
	return values
}

// planned returns the memory to write the result of instr to, or nil.
func (m *tapeMachine) planned(instr *execOp) Value {
	if m.pc < len(m.memory) && m.p.instructions[m.pc] == tapeInstr(instr) {
		return m.memory[m.pc]
	}
	return nil
}
