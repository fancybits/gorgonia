package gorgonia

import (
	"fmt"
	"hash/crc32"
	"unsafe"

	"gorgonia.org/tensor"
)

// memoryChecker runs the program of a tapeMachine and checks that nothing is
// written to while something still reads it.
type memoryChecker struct {
	// what kept values and the caller's hold, also after later runs
	keep map[*tensor.Dense]uint32
}

func bytesOf(v Value) []byte {
	d, ok := v.(*tensor.Dense)
	if !ok || d.MemSize() == 0 {
		return nil
	}
	n := int(d.MemSize())
	return (*[1 << 30]byte)(unsafe.Pointer(d.Uintptr()))[:n:n]
}

func (c *memoryChecker) sum(v Value) uint32 {
	if b := bytesOf(v); b != nil {
		return crc32.ChecksumIEEE(b)
	}
	return 0
}

func overlap(a, b []byte) bool {
	if len(a) == 0 || len(b) == 0 {
		return false
	}
	a0, b0 := uintptr(unsafe.Pointer(&a[0])), uintptr(unsafe.Pointer(&b[0]))
	return a0 < b0+uintptr(len(b)) && b0 < a0+uintptr(len(a))
}

func (c *memoryChecker) run(m *tapeMachine) (err error) {
	if c.keep == nil {
		c.keep = map[*tensor.Dense]uint32{}
	}
	sums := map[register]uint32{}
	for ; m.pc < len(m.p.instructions); m.pc++ {
		instr := m.p.instructions[m.pc]
		if _, ok := instr.(free); ok {
			continue // it reads nothing on a CPU
		}
		op, isOp := instr.(*execOp)
		for _, r := range instr.reads() {
			if got := c.sum(m.getValue(r)); got != sums[r] {
				return fmt.Errorf("instruction %d, %v, reads %v, which something has written to since", m.pc, instr, r)
			}
		}
		if isOp {
			// Garbage, in case the op does not write all of its result.
			if p := m.planned(op); p != nil {
				b := bytesOf(p)
				for i := range b {
					b[i] = 0xa5
				}
				if p.Dtype() == tensor.Bool {
					for i := range b {
						b[i] = byte(i & 1)
					}
				}
				for _, r := range instr.reads() {
					if got := c.sum(m.getValue(r)); got != sums[r] {
						return fmt.Errorf("instruction %d, %v, is to write to its input %v", m.pc, instr, r)
					}
				}
			}
		}
		var inputs []Value
		for _, r := range instr.reads() {
			inputs = append(inputs, m.getValue(r))
		}
		if err := instr.exec(m); err != nil {
			return err
		}
		w := instr.writes()
		if w.id < 0 {
			continue
		}
		if isOp && !op.useUnsafe {
			for i, r := range instr.reads() {
				if got := c.sum(inputs[i]); got != sums[r] {
					return fmt.Errorf("instruction %d, %v, has written to its input %v", m.pc, instr, r)
				}
			}
			if _, ok := op.op.(NewResultDoer); ok {
				for i := range inputs {
					if overlap(bytesOf(inputs[i]), bytesOf(m.getValue(w))) {
						return fmt.Errorf("instruction %d, %v, shares memory with input %d", m.pc, instr, i)
					}
				}
			}
		}
		sums[w] = c.sum(m.getValue(w))
		if _, ok := instr.(loadArg); ok {
			c.remember(m.getValue(w))
		}
	}
	for _, n := range m.keep {
		r := m.locMap[n]
		if got := c.sum(n.Value()); got != sums[r] {
			return fmt.Errorf("something has written to the result %v", n)
		}
		if !m.reuseResults {
			c.remember(n.Value())
		}
	}
	for d, want := range c.keep {
		if c.sum(d) != want {
			return fmt.Errorf("something has written to a tensor%v that is an input or an earlier result", d.Shape())
		}
	}
	return m.finish()
}

func (c *memoryChecker) remember(v Value) {
	if d, ok := v.(*tensor.Dense); ok {
		c.keep[d] = c.sum(d)
	}
}

// inputChanged is to be called when the caller writes to an input. That also
// changes a result that is the input under another shape.
func (c *memoryChecker) inputChanged(v Value) {
	for d := range c.keep {
		if overlap(bytesOf(d), bytesOf(v)) {
			delete(c.keep, d)
		}
	}
}
