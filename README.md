## GRPO From Scratch

### Journal

First thing I did was recreate RoPE.
1. I started by first, creating RoPE as a function of a vector $x$, position $p$. This function would then rotate the vector pased on it's position. Once this was done and working, I refactored the code to work with $N \times \mathrm{sequence\space length} \times \mathrm{dim}$ inputs to mirror how you would actually use it in a model. I wrote pytests to make sure the function worked. Then, I went for efficiency, I turned the function into an `nn.Module` and created (non-persistent) buffers for everything I could. Lastly, I tested with new class functionality and it worked.