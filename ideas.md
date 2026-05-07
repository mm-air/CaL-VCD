=========================================================================

IDEA 2: 
Type-Conditioned Counterfactual Decoding for Visual Commitment Hallucination

Type-conditioned counterfactual contrastive decoding, where the perturbation is not generic but chosen to destroy the specific evidence required by the current visual commitment.

compute VCD, but different types of VCD depending on the word type.
For every token probability distribution, Find the most common type (top-k) of token logit (i.e. noun, etc) (i.e. 7 of the token logits are nouns out of the top-10). Watever they are associated with (object, attribute, hallucination), choose the correct VCD
- Object existence - standard VCD
- Attribute - VCD with image with Greyscale (i.e. if attribute is colour) or object-masked image
- Relations - VCD with relevant region masked. Maybe use GroundingDINO/SAM to find where the relation in an image is i.e. take a word you know is grounded in the image, and compare it one which may be uncertain?

Can either masked or shuffle pixels


You need to prove three things:

- Word-logit/type-conditioned routing beats query-level augmentation routing - Compare against VACoDe and Self-Aug-style query augmentation.
- Evidence-specific perturbation beats generic perturbation. For example, colour attributes should benefit more from greyscale/colour perturbation than from random noise; relations should benefit more from relation-region perturbation than from global blur/noise.
- Sparse triggering is efficient - Compare against full-token VCD/VGS and random sparse triggering at the same compute.


SEE load_model.py fBOTTOM or THE METHOD ON HOW VCD IS APPLIED
Basically, see top-k candidates, find what type they are. Depending on what types there are, say, from the top-5 candidates, 
they are all either object or attribute, perform these passthroughs (so 2 extra passthroughs). Then, apply the VCD logits of that 
type to their respective logits in the original passthrough 
i.e. compare candidate token which is object to VCD logit, and the candidate token which is attribute to VCD attribute

I would try to NOT refer to it to routing to the correct VCD. If i have another paper related to ROUTING, it may seem like my whole PhD surrounds it. Just refer to it as Type-Condition VCD or something.

=========================================================================

IDEA 3: 
Relation-Localized Counterfactual Decoding for MLLM Relation Hallucination

Perform relation-local counterfactual contrastive decoding at the exact moments when an autoregressive MLLM is about
to generate a relation commitment.. Unlike VCD/VGS, which use generic degraded images, we construct relation-breaking but object-preserving counterfactuals, so the contrastive signal tests the predicate itself rather than object existence.

For a given token/word, see the 

for relation hallucination, mask different things for the relation, pefrom passthroughs of each, then compare all logits
mask subject only;
mask object only;
mask union box;
shuffle pixels in the subject-object interaction region;
keep objects but disrupt the spatial bridge between them.
Add them all up, or find average or something, or the max, then find difference between that and the original

But I would strongly prefer object-preserving relation counterfactuals, because masking subject/object partly tests object existence, not relation grounding.

problem with this though is if done on every word, thats like 4 passthroughs for every word, so only do it on words which are likely relational words

Possible theroetical angle:
Relation hallucination is not object hallucination;
therefore relation mitigation should test predicate dependence
rather than object dependence.

Maybe use GroundingDINO/SAM to find where the relation in an image is i.e. take a word you know is grounded in the image, and compare it one which may be uncertain?

=========================================================================


I think idea 3 is expanding on the relation branch of idea 2. So what i woul ddo is make a paper of idea 2, and then maybe if theres room for improvement for relation hallucination specifically, put this as its own novel submission somewhere else in its own paper

idea 3 is probably more novel, but more narrow. Idea 2 may be better if it shows good results