import torch

class KVCache:
    def __init__(self, n_layer):
        # 12 layers -> 12 empty slots fo K, and 12 empty slots for V
        self.k = [None] * n_layer
        self.v = [None] * n_layer

    @property

    def seq_len(self):
        # ask: "how many tokens are currently stored in the cache?"

        if self.k[0] is None:
            return 0

        #shape is(B, n_head, T, head_dim), so size(2) is T
        return self.k[0].size(2)

    def update(self, layer_idx, k_new, v_new):
        # k_new and v_new have shape: (B, n_head, T_new, head_dim)
        if self.k[layer_idx] is None:
            # first time seeing this layer (prefill): just store them
            self.k[layer_idx] = k_new
            self.v[layer_idx] = v_new
        else:
            #later steps (decode): stick the new token(s) onto the end of dim=2
            self.k[layer_idx] = torch.cat([self.k[layer_idx], k_new], dim=2)
            self.v[layer_idx] = torch.cat([self.v[layer_idx], v_new], dim=2)

        # return all cached keys and values for this layer so attention can use them

        return self.k[layer_idx], self.v[layer_idx]

    def memory_bytes(self):
        # total bytes currently stored across all layers for both k and v
        total = 0
        for k_tensor, v_tensor in zip(self.k, self.v):
            if k_tensor is not None:
                #numel() = count of numbers, element_size() =bytes per number 4 for f32
                total += k_tensor.numel() * k_tensor.element_size()
                total += v_tensor.numel() * v_tensor.element_size()
            return total

if __name__ ==  "__main__":
    # small standalone test with fake random tensors (no gpt2 is used here)

    cache = KVCache(n_layer=12)
    print("start:       seq_len=", cache.seq_len)

    #pretend a 4 token prompt just went through layer 0

    k_prompt = torch.randn(1, 12, 4, 64)
    v_prompt = torch.randn(1, 12, 4, 64)

    k_all, v_all = cache.update(layer_idx=0, k_new=k_prompt, v_new=v_prompt)
    print("After prompt: shape=", tuple(k_all.shape), "seq_len=", cache.seq_len)

    #pretending only 1 newly generated token just went through layer 0

    k_new = torch.randn(1, 12, 1, 64)
    v_new = torch.randn(1, 12, 1, 64)
    k_all, v_all = cache.update(layer_idx=0, k_new=k_new, v_new=v_new)
    print("After 1 step: shape =", tuple(k_all.shape), "seq_len", cache.seq_len)
    

