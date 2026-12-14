from lit import embed as embed_mod
from lit.schemas import Chain

FLOOR_TEXT = (
    "Every morning, fresh bread arrives at the local bakery before the shop opens, "
    "filling the air with a warm, yeasty scent that draws neighbors from several blocks away."
)


def compute_similarity(chain: Chain) -> Chain:
    orig_vec = embed_mod.embed(chain.original)
    hops = []
    for hop in chain.hops:
        if hop.hop == 0:
            hops.append(hop.model_copy(update={"similarity": 1.0}))
        else:
            vec = embed_mod.embed(hop.text)
            sim = embed_mod.cosine_sim(orig_vec, vec)
            hops.append(hop.model_copy(update={"similarity": sim}))
    return chain.model_copy(update={"hops": hops})


def compute_floor_similarity(chain: Chain) -> Chain:
    orig_vec = embed_mod.embed(chain.original)
    floor_vec = embed_mod.embed(FLOOR_TEXT)
    floor_sim = embed_mod.cosine_sim(orig_vec, floor_vec)
    return chain.model_copy(update={"floor_similarity": floor_sim})
