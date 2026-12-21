#### SLAMMO.PY INTRO. #### \

'''
Slammo.py, a custom SLM built using python standard libraries (excluding I/O Management).
Slammo is implemented using a new, custom algorithm (still in development) built for text generation and runs cheaply without a Neural Network, and without any typical pre-built architectures.


Slammo started 'life' as a basic chatbot built from first principles (probability with character pairs), and evolved into this chaotic hybrid mass.


And no, Slammo is not an N-Gram!!!

* @Author          : Ann
* @Acknowledgments : https://github.com/RAT-5272
* @Licence         : MIT
* @Contributing    : Contribute.md (X)
* @Status          : In development.
* @Version         : v1.1.0 (Pre-release)

### Internal trackers: ###
1. SLMB v1
2. ~v1.1.9
3. pyinstaller.exe --onefile --windowed --icon="../icon/Slammo!Logo.ico" Slammo.py
4. // Added like, one new thing, but it's a pretty big one so I'm jumping from v1.1.5 to v1.1.8,
    // |->  because I need to release another version at v1.2.0, but I'm not ready _JUST_ yet.
5. // Added more datasets, tweaked the UI and some other things,
6. The big thing I added was pretraining, I have the systems in place to expand it, and eventually add document next token prediction pre-training, but, not rn, I can't be bothered rn lol.
'''

##### .END OF INTRO. ##### /

# vvv --- IMPORTS --- VVV #
import os
import re
import math
import random
import datetime
from collections import defaultdict, Counter
import struct
import subprocess
import sys as System

os.system("")

# External module handler >
ModuleToInstall = ""

while True:
    try:
        import moderngl
        import pyttsx3
        from PIL import Image
        break  # Exits the loop once all imports succeed
    except ImportError as ModuleThatErrored:
        if (ModuleThatErrored.name == "PIL"):
            ModuleToInstall = "pillow"
        else:
            ModuleToInstall = ModuleThatErrored.name
        print(f"Installing {ModuleToInstall}...")
        subprocess.check_call([System.executable, "-m", "pip", "install", ModuleToInstall])
        importlib.invalidate_caches()
        # External module handler <
# ^^^ --- IMPORTS --- ^^^ #


### --- ###
'''
TODO:
    - 1 - Add another pre-Training step where Slammo needs to predict just the next word of an incomplete document
        until the document reaches the end (until it reaches a terminator),
        Slammo would fill in the word, if it's an exact match they will be rewarded and move onto the next token in the sentence.
        If the token is wrong Slammo is punished and the file moves on to the next word but makes the currently filled in tokens match
        what is supposed to be there rather than what Slammo generated. (Bad explanation, I'm sorry.)
    
    
    - 2 - Add another pre-Training step where Slammo is tasked with providing 1-word answers to 1-word inputs,
        specifically, Slammo would be provided with a word like "Happy" and have to output a word with a matching association.
        Simulated example:
            ```
                "Happy" -> "Positive" (REWARD)
                "Happy" -> "Good"     (REWARD)
                "Happy" -> "Bad"      (PUNISH)
            ```
            
            
        Obviously, this doesn't really account for context, but will just be designed to help Slammo with synonyms and general mood associations.

    - 3 - Bug fixesssssssssssssssz (And Slammo engine optimization / fixing oversights.)  done a bit.
    
    - 4 - Code cleanup and commenting. (Kinda done, refactored file to be a _LITTLE BIT_ better, more Object-Orientated, but still lot's of issues with snake_case, clarity and stuff, And also with K.I.S.S.)

    - 5 - Holy crap, more commenting needs to be done here loll.
    
    - 6 - Add a Contributing-related document.
    
    - 7 - Retrain Slammo for v1.1.9.

'''


### --- ###
# =====================================================================
# vvv GLOBAL VARIABLES & CONFIGURATION SH-T vvv
# =====================================================================
PlaceholderDataset = """# Conversational Training Data format: Q = A
hello = Hello! How can I assist you today?
hi = Hi there! What's on your mind?
hey = Hey! Great to meet you.
how are you? = I am running smoothly, thank you for asking!
what is your name? = I am a Small Language Model built entirely from scratch in Python.
who created you? = I was built using statistical language modeling without neural network libraries.
what can you do? = I can chat, learn from conversations, and generate coherent text.
what are you doing? = I am computing and continually learning from your input.
are you overcomplicated? = I am totally uncomplicated and completely unbothered!
what is your purpose? = My purpose is being helpful and answering questions.
tell me a fact = Did you know honey never spoils? Archaeologists have found edible honey thousands of years old.
bye = Goodbye! Have a fantastic day ahead!
goodbye = See you later! Take care.
"""

# Repetition Exclusion Dictionary (stopwords, pronouns, prepositions, and auxiliaries)
WordExclusions = {
    # Conjunctions & Articles
    "and", "but", "or", "nor", "so", "yet", "the", "a", "an", "as", "if", "then", "because", "while",
    # Pronouns
    "i", "i'm", "im", "me", "my", "myself", "mine",
    "you", "you're", "your", "yours", "yourself",
    "he", "he's", "him", "his", "himself",
    "she", "she's", "her", "hers", "herself",
    "it", "it's", "its", "itself",
    "we", "we're", "us", "our", "ours", "ourselves",
    "they", "they're", "them", "their", "theirs", "themselves",
    "this", "that", "these", "those", "what", "which", "who", "whom", "the",
    # Prepositions
    "to", "of", "in", "on", "at", "by", "for", "with", "about", "into", "through",
    "during", "before", "after", "above", "below", "from", "up", "down", "over", "under",
    # Auxiliary verbs & Common words
    "is", "am", "was", "were", "be", "been", "being", # ```"are",```.
    "have", "has", "had", "do", "does", "did", "don't", "doesn't", "didn't",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "not", "no", "just", "also", "too", "very"
}

# Context window & planner injection defaults
DefaultContextWindow = 12
DefaultPlannerInjectionLimit = 1

# Interpolation weights balancing global (look-back) and local (grammar) context
DefaultL4 = 0.25          # Quadgram (Immediate Grammar)
DefaultL3 = 0.20          # Trigram
DefaultL2 = 0.10          # Bigram
DefaultLRoot = 0.10       # Root-Skip-Gram
DefaultL1 = 0.05          # Unigram
DefaultLPrompt = 0.12     # Entire User Prompt Literal Match
DefaultLMsg = 0.10        # Entire Generation History Match
DefaultLSemantic = 0.08   # Entire Prompt Semantic Embedding Match
DefaultLCopy = 0.35       # Input-Copy Slot Match (only active when a learned copy rule triggers)

# ARFL Tuning Globals
DefaultEpochs = 15
DefaultSampleSize = 10
DefaultTargetSimilarity = 0.70
DefaultTargetKeytermRatio = 0.80
DefaultScoreRestoreThresholder = 0.6
DefaultReward = 2.0
DefaultDocPretrainEpochs = 25
SlammoVoice = pyttsx3.init()
SlammoSpeaks = True

CommandsList = '''
 Commands:
 |- ('Exit', or a variation of 'goodbye' will quit. );
 |- ('/temp <float>' to tune the Temperature.       );
 |- ('/speak <0-1>' to toggle the TTS mode.         );
 |_ ('/pretrain [path]' to run DocumentPretraining. );
'''

# =====================================================================
# ^^^ GLOBAL VARIABLES & CONFIGURATION SH-T ^^^
# =====================================================================


# =====================================================================
# Main class, thing that encapsulates all other classes.
# =====================================================================
class Slammo:
    # VVV --- SELFs. --- VVV #
    def __init__(self, context_window: int = DefaultContextWindow, planner_injection_limit: int = DefaultPlannerInjectionLimit):
        self.context_window = context_window
        self.planner_injection_limit = planner_injection_limit
        self.repetition_exclusions = WordExclusions

        self.unigram_counts = Counter()
        self.bigram_counts = defaultdict(Counter)
        self.trigram_counts = defaultdict(Counter)
        self.quadgram_counts = defaultdict(Counter) 
        self.root_bigram_counts = defaultdict(Counter)
        
        self.l4 = DefaultL4
        self.l3 = DefaultL3
        self.l2 = DefaultL2
        self.l_root = DefaultLRoot
        self.l1 = DefaultL1
        self.l_Prompt = DefaultLPrompt
        self.l_msg = DefaultLMsg
        self.l_semantic = DefaultLSemantic
        self.l_copy = DefaultLCopy

        self.context_associations = defaultdict(Counter)
        self.response_cooccurrences = defaultdict(Counter)
        self.copy_pattern_scores = defaultdict(Counter)
        
        self.BOS = "<BOS>"
        self.EOS = "<EOS>"
        self.COPY_TOKEN = "<COPY>"
        self.total_words = 0
        self.trained = False
        self.default_temperature = 0.348

        # Headless OpenGL Compute Context (Standard Lib buffer packing)
        self.GLCompute = self.OpenGLAccelerator()

        # Nested class module instances
        self.ParsingContextAndLanguage = self.ParsingContextAndLanguage(self)
        self.BrainGeneration = self.BrainGeneration(self)
        self.Training = self.Training(self)
        self.DocumentPretraining = self.DocumentPretraining(self)
        self.Generate = self.Generate(self)
    # ^^^ --- SELFs. --- ^^^ #

    # VVV --- Crappy GPU acceleration. --- VVV #
    class OpenGLAccelerator:
        """Manages The OpenGL 4.3+ shader."""
        def __init__(self):
            try:
                self.ctx = moderngl.create_context(standalone=True)
                self.available = True
                self._compile_shaders()
            except Exception as e:
                print(f"[!] Warning: OpenGL Context could not be created ({e}). Falling back to CPU.")
                self.available = False

        def _compile_shaders(self):
            shader_source = """
            #version 430
            layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

            layout(std430, binding = 0) readonly buffer BufferA {
                uint str_a[64 * 64];
            };
            layout(std430, binding = 1) readonly buffer BufferB {
                uint str_b[64 * 64];
            };
            layout(std430, binding = 2) readonly buffer Lens {
                uvec2 lens[64];
            };
            layout(std430, binding = 3) writeonly buffer Results {
                float dists[64];
            };

            void main() {
                uint idx = gl_GlobalInvocationID.x;
                if (idx >= 64) return;

                uint len_a = lens[idx].x;
                uint len_b = lens[idx].y;

                if (len_a == 0) { dists[idx] = float(len_b); return; }
                if (len_b == 0) { dists[idx] = float(len_a); return; }

                uint dp[65];
                for (uint j = 0; j <= len_b; j++) {
                    dp[j] = j;
                }

                for (uint i = 1; i <= len_a; i++) {
                    uint prev = dp[0];
                    dp[0] = i;
                    uint char_a = str_a[idx * 64 + (i - 1)];

                    for (uint j = 1; j <= len_b; j++) {
                        uint temp = dp[j];
                        uint char_b = str_b[idx * 64 + (j - 1)];
                        uint cost = (char_a == char_b) ? 0 : 1;

                        uint insertion = dp[j] + 1;
                        uint deletion = dp[j - 1] + 1;
                        uint substitution = prev + cost;

                        dp[j] = min(min(insertion, deletion), substitution);
                        prev = temp;
                    }
                }
                dists[idx] = float(dp[len_b]);
            }
            """
            self.program = self.ctx.compute_shader(shader_source)

        def batch_levenshtein(self, pairs: list[tuple[str, str]]) -> list[float]:
            n = len(pairs)
            if not self.available or n == 0 or n > 64:
                return [None] * n

            max_len = 64
            # Allocate raw binary buffers using standard library bytearray
            a_data = bytearray(64 * max_len * 4)
            b_data = bytearray(64 * max_len * 4)
            lens_data = bytearray(64 * 8)

            for i, (s1, s2) in enumerate(pairs):
                s1_enc = s1.encode("ascii", "ignore")[:max_len]
                s2_enc = s2.encode("ascii", "ignore")[:max_len]
                
                struct.pack_into("<II", lens_data, i * 8, len(s1_enc), len(s2_enc))
                
                for char_idx, byte_val in enumerate(s1_enc):
                    offset = (i * max_len + char_idx) * 4
                    struct.pack_into("<I", a_data, offset, byte_val)

                for char_idx, byte_val in enumerate(s2_enc):
                    offset = (i * max_len + char_idx) * 4
                    struct.pack_into("<I", b_data, offset, byte_val)

            buf_a = self.ctx.buffer(bytes(a_data))
            buf_b = self.ctx.buffer(bytes(b_data))
            buf_lens = self.ctx.buffer(bytes(lens_data))
            buf_out = self.ctx.buffer(reserve=64 * 4)

            buf_a.bind_to_storage_buffer(0)
            buf_b.bind_to_storage_buffer(1)
            buf_lens.bind_to_storage_buffer(2)
            buf_out.bind_to_storage_buffer(3)

            # Dispatch GPU Workgroup
            self.program.run(group_x=1)

            out_raw = buf_out.read()
            results = list(struct.unpack(f"{n}f", out_raw[:n * 4]))

            buf_a.release()
            buf_b.release()
            buf_lens.release()
            buf_out.release()

            return results
    # ^^^ --- Crappy GPU acceleration. --- ^^^ #


    '''
        In simple, one core part of the following class analyzes words that appear together frequently and associates them together,
        this helps with Slammo's generalization and grammar and sh-t,
        it helps because Slammo will now not see words as disconnected islands, but as a sort of "cloud" of association?
        (I'm not very good at explaining this.)
    '''
    # VVV --- Main stuff --- VVV #
    class ParsingContextAndLanguage:
        def __init__(self, master: "Slammo"):
            self.master = master
            self.prefixes = {"un", "dis", "re", "pre", "mis", "over", "under", "sub", "anti", "inter"}
            self.suffixes = {"ed", "ing", "ly", "tion", "'s", "es", "ment", "ness", "er", "est", "ful", "less", "able", "ible"}

            '''
            In simple, the following class analyzes words that appear together frequently and associates them together,
            this helps with Slammo's generalization and grammar and sh-t,
            it helps because Slammo will now not see words as disconnected islands, but as a sort of "cloud" of association?
            (I'm not very good at explaining this.)
            '''
            # ""WordEmbeddings"" state
            self.cooccurrence = defaultdict(Counter)
            self.vector_norms = {}
            self.exclusions = self.master.repetition_exclusions
            self._cos_cache = {}
            self._keywords_cache = {}

        # --- Morphology & Tokenization ---
        def _SplitMorphologyEngine(self, word: str) -> list[str]:
            """Separates Tokens into roots, prefixes, and tenses/suffixes safely."""
            if not word.isalpha() or len(word) < 5:
                return [word]
                
            parts = []
            current = word
            
            for pref in self.prefixes:
                if current.startswith(pref) and len(current) - len(pref) >= 3:
                    parts.append(f"<{pref}>")
                    current = current[len(pref):]
                    break
                    
            root = current
            suffix_part = None
            
            for suff in self.suffixes:
                if current.endswith(suff) and len(current) - len(suff) >= 3:
                    suffix_part = f"<{suff}>"
                    root = current[:-len(suff)]
                    break
                    
            parts.append(root)
            if suffix_part:
                parts.append(suffix_part)
                
            return parts

        def tokenize(self, text: str) -> list[str]:
            text = re.sub(r"[’‘]", "'", text.lower())
            raw_Tokens = re.findall(r"```[a-z0-9_+-]*|\n|(?<!\w)[:;][\-^']?(?:[)dp(/\\><*o]+|3)(?!\w)|\w+(?:[-']\w+)*|[^\w\s]", text, re.UNICODE)
            
            FinalTokens = []
            for t in raw_Tokens:
                if "-" in t or "'" in t or not t.isalpha():
                    FinalTokens.append(t)
                else:
                    FinalTokens.extend(self._SplitMorphologyEngine(t))
                    
            return FinalTokens

        def detokenize(self, Tokens: list[str]) -> str:
            combined = []
            
            # Strip out any control tokens as a safety net
            clean_Tokens = [t for t in Tokens if t not in {":ANS:", "<BOS>", "<EOS>", "<COPY>"}]
            
            for t in clean_Tokens:
                if t.startswith("<") and t.endswith(">") and len(t) > 2:
                    inner = t[1:-1]
                    if inner in self.prefixes:
                        combined.append(inner + "@@PREFIX@@") 
                    elif inner in self.suffixes:
                        # Only attach suffix if the previous item ends in actual letters (not punctuation)
                        if combined and combined[-1].isalpha() and not combined[-1].endswith("@@PREFIX@@"):
                            combined[-1] += inner 
                        elif combined and combined[-1].endswith("@@PREFIX@@"):
                            combined[-1] = combined[-1].replace("@@PREFIX@@", inner)
                        else:
                            combined.append(inner)
                    else:
                        combined.append(t)
                else:
                    if combined and combined[-1].endswith("@@PREFIX@@"):
                        combined[-1] = combined[-1].replace("@@PREFIX@@", t) 
                    else:
                        combined.append(t)
                        
            text = " ".join(combined)
            text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)

            def _format_prose(s: str) -> str:
                s = re.sub(r"(\w)\s*-\s*(\w)", r"\1-\2", s)
                # Rejoin split contractions/possessives without gluing quotes to surrounding words. #
                s = re.sub(r"\b(\w+)\s*[’‘']\s*(s|t|m|d|re|ve|ll)\b(?![’‘'])", r"\1'\2", s, flags=re.IGNORECASE)
                # Trim only the inner spaces of paired single quotes. #
                s = re.sub(r"(?<!\w)[’‘']\s*(.*?)\s*[’‘'](?!\w)", r"'\1'", s)
                s = re.sub(r"`\s*(.*?)\s*`", r"`\1`", s)
                # Rejoin space-separated emoticons. #
                s = re.sub(r"(?<!\w)([:;])\s+([\-^']?(?:[)dDpP(/\\><*oO]+|3))(?!\w)", r"\1\2", s)
                s = re.sub(r"\s+([.,!?])", r"\1", s)
                # Strip spaces before normal colons/semicolons, but keep the space before emoticons. #
                s = re.sub(r"\s+([:;])(?![\-^']?(?:[)dDpP(/\\><*oO]+|3)(?!\w))", r"\1", s)
                s = re.sub(r"(?<!\w):d(?!\w)", ":D", s)
                s = re.sub(r"\bi\b", "I", s)
                s = re.sub(r"\bi'(\w+)\b", r"I'\1", s)
                s = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), s)
                return s

            def _format_code_block(block: str) -> str:
                block = re.sub(r"^(```[a-z0-9_+-]+)[ \t]+", r"\1\n", block)
                block = re.sub(r"\s*\.\s*", ".", block)
                block = re.sub(r"(\w)\s+\(", r"\1(", block)
                block = re.sub(r"\(\s+", "(", block)
                block = re.sub(r"\s+\)", ")", block)
                block = re.sub(r"\s+([,:])", r"\1", block)
                block = re.sub(r"\s*'\s*", "'", block)
                return block.strip()

            segments = re.split(r"(```[a-z0-9_+-]*.*?(?:```|$))", text, flags=re.DOTALL)
            out = []
            for seg in segments:
                if seg.startswith("```"):
                    out.append(_format_code_block(seg))
                else:
                    out.append(_format_prose(seg))

            return "".join(out).strip()

        def _is_affix(self, token: str) -> bool:
            return token.startswith("<") and token.endswith(">") and len(token) > 2

        # --- ""Word Embeddings"" / Semantic Similarity ---
        def update_from_sequence(self, Tokens: list[str], window: int = 3):
            """Builds co-occurrence counts using a semantic context window that skips subword fragments and exclusions.""" # Technical järgen is pointless, change to English in future. #
            semantic_indices = [] # // Initialize // #
            for i, t in enumerate(Tokens):
                is_affix = t.startswith("<") and t.endswith(">") and len(t) > 2
                is_punct = not t.isalnum() and not is_affix
                is_excluded = t.lower() in self.exclusions
                # // Beginning Of Sequence, End Of Sequence. // #
                if not is_affix and not is_punct and not is_excluded and t not in ["<BOS>", "<EOS>", ":ANS:"]:
                    semantic_indices.append(i)
    
    
            for i, token_idx in enumerate(semantic_indices):
                target = Tokens[token_idx]
                for j, ctx_idx in enumerate(semantic_indices):
                    if i != j:
                        dist = abs(i - j)
                        weight = 1.0 if dist <= window else 1.0 / (1.0 + (dist - window))
                        ctx_word = Tokens[ctx_idx]
                        self.cooccurrence[target][ctx_word] += weight

        def compute_norms(self):
            """Computes the Euclidean norm for all word vectors for cosine similarity.""" # Technical järgen is pointless, change to English in future. #
            self._cos_cache.clear()
            self._keywords_cache.clear()
            for word, contexts in self.cooccurrence.items():
                norm = math.sqrt(sum(count**2 for count in contexts.values()))
                self.vector_norms[word] = norm if norm > 0 else 1e-9

        def cosine_similarity(self, w1: str, w2: str) -> float:
            """Calculates cosine similarity between two word vectors.""" # Technical järgen is pointless, change to English in future. #
            if w1 not in self.cooccurrence or w2 not in self.cooccurrence:
                return 0.0
            if w1.lower() in self.exclusions or w2.lower() in self.exclusions:
                return 0.0
            
            pair_key = (w1, w2) if w1 <= w2 else (w2, w1)
            if pair_key in self._cos_cache:
                return self._cos_cache[pair_key]

            # cooccurrence is such a silly word lmfaoo. OO CC RR. OH GOD. NO. WAIT-- NOT THE EXAM BOARD!!!!!!!!!!!!!!!!!!!!!!!!!!! NOOOOOOOOOOOOOOOOOOOO!!!!!!!!!!!!!!
            c1 = self.cooccurrence[w1]
            c2 = self.cooccurrence[w2]
            if len(c1) > len(c2):
                c1, c2 = c2, c1
            dot_product = sum(count * c2[ctx] for ctx, count in c1.items() if ctx in c2)
            
            sim_val = dot_product / (self.vector_norms.get(w1, 1e-9) * self.vector_norms.get(w2, 1e-9))
            self._cos_cache[pair_key] = sim_val
            return sim_val

        def get_most_similar(self, word: str, top_n: int = 5) -> list[tuple[str, float]]:
            """Finds the most semantically similar words based on contextual usage.""" # Technical järgen is pointless, change to English in future. #
            if word not in self.cooccurrence or word.lower() in self.exclusions:
                return []
            
            scores = []
            for vocab_word in self.cooccurrence.keys():
                if vocab_word != word and vocab_word.lower() not in self.exclusions:
                    sim = self.cosine_similarity(word, vocab_word)
                    if sim > 0:
                        scores.append((vocab_word, sim))
            
            scores.sort(key=lambda x: x[1], reverse=True)
            return scores[:top_n]

        def _GetRelatedKeywords(self, root_Tokens: set[str], top_n: int = 10) -> set[str]:
            cache_key = (tuple(sorted(root_Tokens)), top_n)
            if cache_key in self._keywords_cache:
                return self._keywords_cache[cache_key]

            related = set()
            for root in root_Tokens:
                if root in self.master.context_associations:
                    top_words = [word for word, _ in self.master.context_associations[root].most_common(top_n)]
                    related.update(top_words)
                semantically_similar = self.get_most_similar(root, top_n=3)
                related.update([word for word, sim_score in semantically_similar])

            self._keywords_cache[cache_key] = related
            return related

    class BrainGeneration:
        def __init__(self, master: "Slammo"):
            self.master = master
        
        def WritingForBrainFormat(self) -> bytes:
            def _write_str(buf: bytearray, text: str):
                encoded = text.encode("utf-8")
                buf.extend(struct.pack(">I", len(encoded)))
                buf.extend(encoded)
                
            def _write_counter(buf: bytearray, counter: dict):
                buf.extend(struct.pack(">I", len(counter)))
                for key, val in counter.items():
                    _write_str(buf, key)
                    buf.extend(struct.pack(">d", float(val)))
                    
            def _write_nested_counter(buf: bytearray, table: dict, key_arity: int):
                buf.extend(struct.pack(">I", len(table)))
                for key, inner_counter in table.items():
                    if key_arity == 1:
                        _write_str(buf, key)
                    else:
                        for part in key:
                            _write_str(buf, part)
                    _write_counter(buf, inner_counter)

            buf = bytearray(b"SLMB\x02")
            buf.extend(struct.pack(">Qd", int(self.master.total_words), float(self.master.default_temperature)))
            _write_counter(buf, self.master.unigram_counts)
            _write_nested_counter(buf, self.master.bigram_counts, 1)
            _write_nested_counter(buf, self.master.trigram_counts, 2)
            _write_nested_counter(buf, self.master.quadgram_counts, 3)
            _write_nested_counter(buf, self.master.root_bigram_counts, 1)
            _write_nested_counter(buf, self.master.context_associations, 1)
            _write_nested_counter(buf, self.master.response_cooccurrences, 1)
            _write_nested_counter(buf, self.master.ParsingContextAndLanguage.cooccurrence, 1)
            _write_counter(buf, self.master.ParsingContextAndLanguage.vector_norms)
            _write_nested_counter(buf, self.master.copy_pattern_scores, 1)
            return bytes(buf)

        def ReadingForBrainFormat(self, Payload: bytes) -> dict:
            def _read_str(mv: memoryview, pos: int) -> tuple[str, int]:
                if pos + 4 > len(mv):
                    raise ValueError("Truncated string length.")
                length = struct.unpack_from(">I", mv, pos)[0]
                pos += 4
                if pos + length > len(mv):
                    raise ValueError("Truncated string data.")
                text = bytes(mv[pos : pos + length]).decode("utf-8")
                return text, pos + length

            def _read_counter(mv: memoryview, pos: int) -> tuple[Counter, int]:
                if pos + 4 > len(mv):
                    raise ValueError("Truncated counter header.")
                count = struct.unpack_from(">I", mv, pos)[0]
                pos += 4
                if pos + count * 12 > len(mv):
                    raise ValueError("Corrupted counter length.")
                counter = Counter()
                for _ in range(count):
                    key, pos = _read_str(mv, pos)
                    if pos + 8 > len(mv):
                        raise ValueError("Truncated counter value.")
                    val = struct.unpack_from(">d", mv, pos)[0]
                    pos += 8
                    counter[key] = val
                return counter, pos

            def _read_nested_counter(mv: memoryview, pos: int, key_arity: int) -> tuple[defaultdict, int]:
                if pos + 4 > len(mv):
                    raise ValueError("Truncated table header.")
                count = struct.unpack_from(">I", mv, pos)[0]
                pos += 4
                min_entry_size = (4 * key_arity) + 4
                if pos + count * min_entry_size > len(mv):
                    raise ValueError("Corrupted table length.")
                table = defaultdict(Counter)
                for _ in range(count):
                    if key_arity == 1:
                        key, pos = _read_str(mv, pos)
                    else:
                        parts = []
                        for _ in range(key_arity):
                            part, pos = _read_str(mv, pos)
                            parts.append(part)
                        key = tuple(parts)
                    inner_counter, pos = _read_counter(mv, pos)
                    table[key] = inner_counter
                return table, pos

            mv = memoryview(Payload)
            magic = bytes(mv[:5]) if len(mv) >= 5 else b""
            if len(mv) < 21 or magic not in (b"SLMB\x01", b"SLMB\x02"):
                raise ValueError("Invalid or legacy brain format (expected SLMB v1 or v2).")

            pos = 5
            total_words, default_temperature = struct.unpack_from(">Qd", mv, pos)
            pos += 16

            unigram, pos = _read_counter(mv, pos)
            bigram, pos = _read_nested_counter(mv, pos, 1)
            trigram, pos = _read_nested_counter(mv, pos, 2)
            quadgram, pos = _read_nested_counter(mv, pos, 3)
            root_bi, pos = _read_nested_counter(mv, pos, 1)
            ctx_assoc, pos = _read_nested_counter(mv, pos, 1)
            resp_cooc, pos = _read_nested_counter(mv, pos, 1)
            emb_co, pos = _read_nested_counter(mv, pos, 1)
            emb_norms, pos = _read_counter(mv, pos)
            if magic == b"SLMB\x02" and pos < len(mv):
                copy_patterns, pos = _read_nested_counter(mv, pos, 1)
            else:
                copy_patterns = defaultdict(Counter)

            return {
                "unigram_counts": unigram, "bigram_counts": bigram,
                "trigram_counts": trigram, "quadgram_counts": quadgram,
                "root_bigram_counts": root_bi, "context_associations": ctx_assoc,
                "response_cooccurrences": resp_cooc, "total_words": total_words,
                "embeddings_co": emb_co, "embeddings_norms": dict(emb_norms),
                "default_temperature": default_temperature,
                "copy_pattern_scores": copy_patterns,
            }

        def ConstructBrain(self, FilePath: str = "Brain/CerebralBrain.PNG"):
            RawBytes = self.WritingForBrainFormat()
            Payload = struct.pack(">I", len(RawBytes)) + RawBytes
            
            TotalPixels = math.ceil(len(Payload) / 3)
            Width = math.ceil(math.sqrt(TotalPixels))
            Height = math.ceil(TotalPixels / Width)
            
            PaddedPayload = Payload.ljust(Width * Height * 3, b"\x00")
            
            Img = Image.frombytes("RGB", (Width, Height), PaddedPayload)
            Img.save(FilePath, format="PNG")
            print(f"[✓] Brain Constructed and saved to {FilePath}!")

        def UploadBrain(self, FilePath: str = "Brain/CerebralBrain.PNG") -> bool:
            if not os.path.exists(FilePath):
                print(f"Searched: {FilePath} for brain fodder.")
                return False
                
            try:
                Img = Image.open(FilePath).convert("RGB")
                PixelBytes = Img.tobytes()
                
                DataLen = struct.unpack(">I", PixelBytes[:4])[0]
                if 4 + DataLen > len(PixelBytes):
                    raise ValueError("Invalid brain payload length.")
                Payload = PixelBytes[4 : 4 + DataLen]
                BrainData = self.ReadingForBrainFormat(Payload)
                
                self.master.unigram_counts = BrainData["unigram_counts"]
                self.master.bigram_counts = BrainData["bigram_counts"]
                self.master.trigram_counts = BrainData["trigram_counts"]
                self.master.quadgram_counts = BrainData["quadgram_counts"]
                self.master.root_bigram_counts = BrainData["root_bigram_counts"]
                self.master.context_associations = BrainData["context_associations"]
                self.master.response_cooccurrences = BrainData["response_cooccurrences"]
                self.master.total_words = BrainData["total_words"]
                self.master.ParsingContextAndLanguage.cooccurrence = BrainData["embeddings_co"]
                self.master.ParsingContextAndLanguage.vector_norms = BrainData["embeddings_norms"]
                self.master.ParsingContextAndLanguage._cos_cache.clear()
                self.master.ParsingContextAndLanguage._keywords_cache.clear()
                self.master.copy_pattern_scores = BrainData["copy_pattern_scores"]
                self.master.default_temperature = BrainData["default_temperature"]
                self.master.trained = True
                
                print(f"\033[93m[✓] UPLOADED SLAMMO'S BRAIN FROM: {FilePath}!\033[0m")
                return True
            except Exception as e:
                print(f"\033[93m[!] FAILED TO UPLOAD SLAMMO'S BRAIN: {e}\033[0m")
                return False

    class Training:
        def __init__(self, master: "Slammo"):
            self.master = master

        @staticmethod
        def calculate_levenshtein(s1: str, s2: str) -> int:
            if len(s1) < len(s2):
                return Slammo.Training.calculate_levenshtein(s2, s1)
            if len(s2) == 0:
                return len(s1)
            
            previous_row = range(len(s2) + 1)
            for i, c1 in enumerate(s1):
                current_row = [i + 1]
                for j, c2 in enumerate(s2):
                    insertions = previous_row[j + 1] + 1
                    deletions = current_row[j] + 1
                    substitutions = previous_row[j] + (c1 != c2)
                    current_row.append(min(insertions, deletions, substitutions))
                previous_row = current_row
                
            return previous_row[-1]

        def train(self, file_path: str):
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"\033[96mTraining file '{file_path}' not found.\033[0m")

            def _split_outside_code(line: str, sep: str = "=") -> list[str]:
                TRIPLE_TICK = "`" * 3
                parts = []
                current = []
                i = 0
                in_fence = None  # None, TRIPLE_TICK, or "`"

                while i < len(line):
                    if in_fence is None:
                        if line.startswith(TRIPLE_TICK, i):
                            in_fence = TRIPLE_TICK
                            current.append(TRIPLE_TICK)
                            i += 3
                            continue
                        elif line[i] == "`":
                            in_fence = "`"
                            current.append("`")
                            i += 1
                            continue
                        elif line.startswith(sep, i):
                            parts.append("".join(current).strip())
                            current = []
                            i += len(sep)
                            continue
                    else:
                        if line.startswith(in_fence, i):
                            current.append(in_fence)
                            i += len(in_fence)
                            in_fence = None
                            continue

                    current.append(line[i])
                    i += 1

                parts.append("".join(current).strip())
                return parts

            def _format_in_memory(text: str) -> str:
                TRIPLE_TICK = "`" * 3
                text = text.replace("\\n", "\n")
                text = re.sub(
                    rf"{TRIPLE_TICK}(?!python\s)(.*?){TRIPLE_TICK}",
                    lambda m: f"{TRIPLE_TICK}python\n{m.group(1).strip()}\n{TRIPLE_TICK}",
                    text,
                    flags=re.DOTALL,
                )
                return text

            pairs = []
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = _split_outside_code(line, sep="=")
                    if len(parts) < 2:
                        continue
                    q = _format_in_memory(parts[0])
                    a = _format_in_memory(" = ".join(parts[1:]))
                    pairs.append((q, a))

            print(f"\033[93m[*] Training on {len(pairs)} conversational pairs...\033[0m")

            for q_text, a_text in pairs:
                q_Tokens = self.master.ParsingContextAndLanguage.tokenize(q_text)
                a_Tokens = self.master.ParsingContextAndLanguage.tokenize(a_text)

                self.master.ParsingContextAndLanguage.update_from_sequence(q_Tokens + a_Tokens, window=self.master.context_window)

                q_words = [t for t in q_Tokens if re.match(r"^\w+", t) or t.startswith("<")]
                a_words = [t for t in a_Tokens if re.match(r"^\w+", t) or t.startswith("<")]

                for q_tok in q_words:
                    for a_tok in a_words:
                        self.master.context_associations[q_tok][a_tok] += 1

                for i, a_tok1 in enumerate(a_words):
                    for j, a_tok2 in enumerate(a_words):
                        if i != j:
                            self.master.response_cooccurrences[a_tok1][a_tok2] += 1

                # Bridge the question and answer so n-grams learn the transition. #
                seq = [self.master.BOS, self.master.BOS, self.master.BOS] + q_Tokens + [":ANS:"] + a_Tokens + [self.master.EOS]

                for i in range(3, len(seq)):
                    w_prev3 = seq[i - 3]
                    w_prev2 = seq[i - 2]
                    w_prev1 = seq[i - 1]
                    w_curr = seq[i]
                    
                    w_prev_root = self.master.BOS
                    for j in range(i - 1, -1, -1):
                        if not self.master.ParsingContextAndLanguage._is_affix(seq[j]) and seq[j] != self.master.BOS:
                            w_prev_root = seq[j]
                            break

                    self.master.unigram_counts[w_curr] += 1
                    self.master.bigram_counts[w_prev1][w_curr] += 1
                    self.master.trigram_counts[(w_prev2, w_prev1)][w_curr] += 1
                    self.master.quadgram_counts[(w_prev3, w_prev2, w_prev1)][w_curr] += 1
                    self.master.root_bigram_counts[w_prev_root][w_curr] += 1
                    self.master.total_words += 1

            self.master.ParsingContextAndLanguage.compute_norms()
            self.master.trained = True
            print(f"\033[93m[✓] Initial Training complete. Vocabulary size: {len(self.master.unigram_counts)} Tokens.\033[0m")
            self._refine_parameters(pairs, epochs=DefaultEpochs, sample_size=DefaultSampleSize)

        def _refine_parameters(self, pairs: list[tuple[str, str]], epochs: int = DefaultEpochs, sample_size: int = DefaultSampleSize):
            print(f"\033[93m[i] Unlike Loss, the values you see (excluding temperature) scale upwards. Target is a {DefaultTargetSimilarity} Similarity, and {DefaultTargetKeytermRatio} on Keyterms.\033[0m")
            print(f"\033[93m[*] Starting ARFL phase... ({epochs} Geological Epoches.)\033[0m")
            
            target_similarity = DefaultTargetSimilarity 
            target_keyterm_ratio = DefaultTargetKeytermRatio 
            
            def _copy_nested_counter(table: defaultdict) -> defaultdict:
                return defaultdict(Counter, {k: Counter(v) for k, v in table.items()})

            def _get_snapshot() -> dict:
                return {
                    "bigram_counts": _copy_nested_counter(self.master.bigram_counts),
                    "trigram_counts": _copy_nested_counter(self.master.trigram_counts),
                    "quadgram_counts": _copy_nested_counter(self.master.quadgram_counts),
                    "root_bigram_counts": _copy_nested_counter(self.master.root_bigram_counts),
                    "context_associations": _copy_nested_counter(self.master.context_associations),
                    "response_cooccurrences": _copy_nested_counter(self.master.response_cooccurrences),
                    "embeddings_co": _copy_nested_counter(self.master.ParsingContextAndLanguage.cooccurrence),
                    "embeddings_norms": dict(self.master.ParsingContextAndLanguage.vector_norms),
                }

            def _restore_snapshot(snapshot: dict):
                self.master.bigram_counts = _copy_nested_counter(snapshot["bigram_counts"])
                self.master.trigram_counts = _copy_nested_counter(snapshot["trigram_counts"])
                self.master.quadgram_counts = _copy_nested_counter(snapshot["quadgram_counts"])
                self.master.root_bigram_counts = _copy_nested_counter(snapshot["root_bigram_counts"])
                self.master.context_associations = _copy_nested_counter(snapshot["context_associations"])
                self.master.response_cooccurrences = _copy_nested_counter(snapshot["response_cooccurrences"])
                self.master.ParsingContextAndLanguage.cooccurrence = _copy_nested_counter(snapshot["embeddings_co"])
                self.master.ParsingContextAndLanguage.vector_norms = dict(snapshot["embeddings_norms"])

            # Track the current best performing checkpoint. #
            best_state = _get_snapshot()
            best_CompositeScore__CurrentScore__ = -1.0
            best_epoch = 0
            ScoreRestoreThresholder = DefaultScoreRestoreThresholder
            PreviousScore = 0.0
            CompositeScore__CurrentScore__ = 0.0
            reward = DefaultReward

            current_temp = self.master.default_temperature
            temp_direction = 0.0
            prev_sample_score = None
            temp_performance_history = []

            for epoch in range(1, epochs + 1):
                print(f"\033[93m[*] Starting Epoch {epoch}/{epochs}...\033[0m")
                test_batch = random.sample(pairs, min(len(pairs), sample_size))
                
                total_similarity = 0.0
                total_keyterm_score = 0.0
                total_temp = 0.0
                processed_count = 0
                sub_batch_size = 1

                # Process in sub-batches of I/O pairs. #
                for batch_start in range(0, len(test_batch), sub_batch_size):
                    chunk = test_batch[batch_start : batch_start + sub_batch_size]

                    batch_gen = []
                    batch_temps = []
                    for q_raw, a_raw in chunk:
                        fluctuation = random.uniform(-0.15, 0.15)
                        trial_temp = round(max(0.05, min(1.0, current_temp + temp_direction + fluctuation)), 3)
                        batch_temps.append(trial_temp)
                        total_temp += trial_temp
                        resp = self.master.Generate(q_raw, SDG_MaxiTokens=50, Temperature=trial_temp, NumberOfSamples=3)
                        batch_gen.append(resp)

                    # Levenshtein comparison on GPU. #
                    gpu_pairs = [(batch_gen[i].lower(), chunk[i][1].lower()) for i in range(len(chunk))]
                    gpu_dists = self.master.GLCompute.batch_levenshtein(gpu_pairs)

                    for idx, (q_raw, a_raw) in enumerate(chunk):
                        processed_count += 1
                        trial_temperature = batch_temps[idx]
                        generated_resp = batch_gen[idx]
                        max_len = max(len(generated_resp), len(a_raw), 1)

                        if gpu_dists[idx] is not None:
                            dist = gpu_dists[idx]
                        else:
                            dist = self.calculate_levenshtein(generated_resp.lower(), a_raw.lower())

                        similarity = 1.0 - (dist / max_len)
                        total_similarity += similarity
                        
                        q_words = [t for t in self.master.ParsingContextAndLanguage.tokenize(q_raw) if re.match(r"^\w+", t) or t.startswith("<")]
                        truth_Tokens = self.master.ParsingContextAndLanguage.tokenize(a_raw)
                        truth_words = [t for t in truth_Tokens if re.match(r"^\w+", t) or t.startswith("<")]
                        gen_words = set(t for t in self.master.ParsingContextAndLanguage.tokenize(generated_resp) if re.match(r"^\w+", t) or t.startswith("<"))
                        
                        key_truth = set(w for w in truth_words if len(w) > 2 and not w.startswith("<"))
                        if key_truth:
                            matches = len(key_truth.intersection(gen_words))
                            keyterm_score = matches / len(key_truth)
                        else:
                            keyterm_score = 1.0
                        total_keyterm_score += keyterm_score

                        sample_score = (similarity + keyterm_score) / 2.0
                        temp_performance_history.append((sample_score, trial_temperature))

                        if prev_sample_score is not None:
                            temp_delta = trial_temperature - current_temp
                            if sample_score > prev_sample_score:
                                temp_direction = max(-0.12, min(0.12, temp_direction * 0.5 + temp_delta * 0.5))
                            elif sample_score < prev_sample_score:
                                temp_direction = max(-0.12, min(0.12, temp_direction * 0.3 - temp_delta * 0.35))
                            else:
                                temp_direction *= 0.5

                        prev_sample_score = sample_score
                        current_temp = trial_temperature

                        if similarity < target_similarity or keyterm_score < target_keyterm_ratio:
                            self.master.ParsingContextAndLanguage.update_from_sequence(q_words + truth_words, window=self.master.context_window)
                            
                            for q_tok in q_words:
                                for a_tok in truth_words:
                                    self.master.context_associations[q_tok][a_tok] += reward + 1.0
                            
                            for i, a_tok1 in enumerate(truth_words):
                                for j, a_tok2 in enumerate(truth_words):
                                    if i != j:
                                        self.master.response_cooccurrences[a_tok1][a_tok2] += reward

                            q_Tokens_ref = self.master.ParsingContextAndLanguage.tokenize(q_raw)
                            seq = [self.master.BOS, self.master.BOS, self.master.BOS] + q_Tokens_ref + [":ANS:"] + truth_Tokens + [self.master.EOS]
                            for i in range(3, len(seq)):
                                w_prev3, w_prev2, w_prev1, w_curr = seq[i-3], seq[i-2], seq[i-1], seq[i]
                                
                                w_prev_root = self.master.BOS
                                for k in range(i - 1, -1, -1):
                                    if not self.master.ParsingContextAndLanguage._is_affix(seq[k]) and seq[k] != self.master.BOS:
                                        w_prev_root = seq[k]
                                        break

                                self.master.bigram_counts[w_prev1][w_curr] += reward
                                self.master.trigram_counts[(w_prev2, w_prev1)][w_curr] += reward
                                self.master.quadgram_counts[(w_prev3, w_prev2, w_prev1)][w_curr] += reward
                                self.master.root_bigram_counts[w_prev_root][w_curr] += reward

                    # Print progress after every batch completed. #
                    if processed_count % 2 == 0:
                        running_sim = total_similarity / processed_count
                        running_keyterms = total_keyterm_score / processed_count
                        print(f"\033[92m      ↳ [Batch {processed_count // 32}] Processed: {processed_count}/{len(test_batch)} | Running Sim: {running_sim:.2f} | Running Keyterms: {running_keyterms:.2f} | Current Temp: {current_temp:.3f}\033[0m")

                self.master.ParsingContextAndLanguage.compute_norms()
                avg_similarity = total_similarity / len(test_batch)
                avg_temp = total_temp / len(test_batch)
                avg_keyterm = total_keyterm_score / len(test_batch)
                PreviousScore = CompositeScore__CurrentScore__
                CompositeScore__CurrentScore__ = (avg_similarity + avg_keyterm) / 2.0
                
                ## IN DEVELOPMENT SECTION. ## (Needs tuning and developing more to be optimal.) ##
                # If current epoch is better than previous records, save state ## epoch != 1 or epoch != 0 ##
                if CompositeScore__CurrentScore__ > best_CompositeScore__CurrentScore__ and (CompositeScore__CurrentScore__ - PreviousScore <= 0.12) and epoch != 0 and epoch != 1:
                    best_CompositeScore__CurrentScore__ = CompositeScore__CurrentScore__
                    best_epoch = epoch
                    best_state = _get_snapshot()
                    checkpoint_note = "\033[93m [★] Good Slammo! (Probably....)\033[0m"
                    reward += 0.2
                else:
                    checkpoint_note = ""
                    if CompositeScore__CurrentScore__ < (best_CompositeScore__CurrentScore__ - ScoreRestoreThresholder ):
                        _restore_snapshot(best_state)
                        checkpoint_note = f"\033[96m[❌] Bad. Naughty Slammo. (Restored to {best_CompositeScore__CurrentScore__:.2f}).\033[0m"
                        reward = max(0.2, reward - 0.2)

                print(f"\033[93m    [Epoch {epoch}/{epochs}] Avg Temp: {avg_temp:.3f} || Avg Similarity: {avg_similarity:.2f} | Avg Keyterms: {avg_keyterm:.2f}{checkpoint_note}\033[0m")

                if avg_similarity >= target_similarity and avg_keyterm >= target_keyterm_ratio:
                    print(f"\033[92m[✓] ARFL completed early! Model reached required accuracy thresholds.\033[0m")
                    break

            # Revert to the best recorded epoch and average the top-performing temperatures
            _restore_snapshot(best_state)
            if temp_performance_history:
                temp_performance_history.sort(key=lambda x: x[0], reverse=True)
                top_count = max(1, len(temp_performance_history) // 4)
                top_temps = [t for _, t in temp_performance_history[:top_count]]
                self.master.default_temperature = round(sum(top_temps) / len(top_temps), 3)

            print(f"[✓] Restored optimal Slammo weight configuration from Automated Coaching Reinforcement Learning phase of Training Epoch {best_epoch} (Score: {best_CompositeScore__CurrentScore__:.2f}).")
            print(f"[✓] Adopted averaged top-performing Temperature as default: {self.master.default_temperature}")
            ## IN DEVELOPMENT SECTION. ## (Needs tuning and developing more to be optimal.) ##


    """
        This function parses my custom data format for pre-training,
        this method of pre-training is providing Slammo with a document that is truncated at a certain point,
            and getting Slammo to predict the next word in the sequence with reinforcement learning.
            
        the whole point of this is just helping Slammo with things like typos, names, moods, and general conversational structure
        without providing a billion different examples and _hoping_ Slammo generalizes. (This sorta is similar to copy heads in "regular" neural LMs.)
    """
    class DocumentPretraining:
        def __init__(self, master: "Slammo"):
            self.master = master
            self.lists: dict[str, list[str]] = {}
            self.documents: list[dict] = []

        @staticmethod
        def _strip_comments(text: str) -> str:
            """Strips // and /* */ comments while leaving other inline strings and code intact. """
            out = []
            i = 0
            n = len(text)
            in_line_quote = False

            while i < n:
                ch = text[i]
                nxt = text[i + 1] if i + 1 < n else ""

                if ch == '"' and (i == 0 or text[i - 1] != "\\"):
                    in_line_quote = not in_line_quote
                    out.append(ch)
                    i += 1
                elif ch == "\n":
                    # Reset quote state on newline so an unclosed quote never swallows later stuff&sh*t™. #
                    in_line_quote = False
                    out.append(ch)
                    i += 1
                elif not in_line_quote and ch == "/" and nxt == "*":
                    end = text.find("*/", i + 2)
                    if end == -1:
                        break
                    out.append("\n" * text[i:end + 2].count("\n"))
                    i = end + 2
                elif not in_line_quote and ch == "/" and nxt == "/" and (i == 0 or text[i - 1] != ":"):
                    end = text.find("\n", i + 2)
                    if end == -1:
                        break
                    i = end
                else:
                    out.append(ch)
                    i += 1

            return "".join(out)

        @staticmethod
        def _extract_brace_block(text: str, open_brace_idx: int) -> tuple[str, int]:
            """Extracts text inside balanced { ... } so inner tags like {cn} don't too close early."""
            depth = 1
            i = open_brace_idx + 1
            n = len(text)
            while i < n and depth > 0:
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                i += 1
            if depth != 0:
                raise ValueError("Unclosed '{' in DocumentContents block.")
            return text[open_brace_idx + 1 : i - 1], i

        def parse_file(self, file_path: str) -> tuple[dict[str, list[str]], list[dict]]:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"\033[96mDocument pretraining file '{file_path}' not found.\033[0m")

            with open(file_path, "r", encoding="utf-8") as f:
                raw_text = f.read()

            cleaned = self._strip_comments(raw_text)

            # Parse named lists: @@AnyName : { "a", "b", ... }@@, hopefully never match @@CorrectWord : {var}@@ or @@DocumentContents@@. #
            lists: dict[str, list[str]] = {}
            list_pattern = re.compile(r"@@\s*([A-Za-z_]\w*)\s*:\s*\{(.*?)\}\s*@@", re.DOTALL)
            list_spans_to_remove = []
            for match in list_pattern.finditer(cleaned):
                list_name = match.group(1)
                if list_name.lower() in {"correctword", "documentcontents"}:
                    continue
                list_body = match.group(2)
                items = re.findall(r'"((?:\\.|[^"\\])*)"', list_body)
                if not items:
                    items = re.findall(r"'((?:\\.|[^'\\])*)'", list_body)
                if items:
                    lists[list_name] = items
                    list_spans_to_remove.append(match.span())

            # Remove list blocks in reverse order to maintain validity. #
            cleaned_docs = cleaned
            for start, end in reversed(list_spans_to_remove):
                cleaned_docs = cleaned_docs[:start] + cleaned_docs[end:]

            # Parse the documents. #
            documents: list[dict] = []
            doc_header_pattern = re.compile(r"@@\s*DocumentContents\s*@@\s*:\s*\{", re.IGNORECASE)
            search_pos = 0

            while True:
                match = doc_header_pattern.search(cleaned_docs, search_pos)
                if not match:
                    break

                open_idx = match.end() - 1
                body_raw, after_brace_idx = self._extract_brace_block(cleaned_docs, open_idx)
                search_pos = after_brace_idx

                # Strip outer quotes, this should tolerate missing closing quotes before the closing curly-brace. #
                template = body_raw.strip()
                if template.startswith('"') and template.endswith('"') and len(template) >= 2:
                    template = template[1:-1]
                elif template.startswith('"'):
                    template = template[1:].rstrip()

                # Parse the (@@Reward: x, @@Punish: y) or (@@Reward: x@@, @@Punish: y@@). #
                reward = 0.3
                punish = -0.3
                meta_match = re.match(r"\s*\((.*?)\)", cleaned_docs[after_brace_idx:], re.DOTALL)
                if meta_match:
                    meta_text = meta_match.group(1)
                    search_pos = after_brace_idx + meta_match.end()
                    r_match = re.search(r"(?:@@\s*)?Reward\s*:\s*([+-]?\d+(?:\.\d+)?)(?:\s*@@)?", meta_text, re.IGNORECASE)
                    p_match = re.search(r"(?:@@\s*)?Punish(?:ment)?\s*:\s*([+-]?\d+(?:\.\d+)?)(?:\s*@@)?", meta_text, re.IGNORECASE)
                    if r_match:
                        reward = abs(float(r_match.group(1)))
                    if p_match:
                        punish = -abs(float(p_match.group(1)))

                documents.append({
                    "template": template.strip(),
                    "reward": reward,
                    "punish": punish,
                })

            self.lists = lists
            self.documents = documents
            return lists, documents

        def instantiate_document(self, doc: dict, lists: dict[str, list[str]]) -> dict:
            """Resolves random list picks, extracts @@CorrectWord@@, and splits at @@Truncere@@."""
            text = doc["template"]
            variables: dict[str, str] = {}

            # Resolve @@ListName[r](varName)@@, (r is a random asset in the list, while varname is simply what stores that so I can compare if Slammo got it right or not. #
            def _replace_list_ref(m: re.Match) -> str:
                list_name = m.group(1)
                var_name = m.group(2)
                if list_name not in lists or not lists[list_name]:
                    raise ValueError(f"List '{list_name}' referenced in document was not defined.")
                chosen = random.choice(lists[list_name])
                if var_name:
                    variables[var_name] = chosen
                return chosen

            text = re.sub(
                r"@@\s*([A-Za-z_]\w*)\s*\[\s*r\s*\](?:\s*\(\s*([A-Za-z_]\w*)\s*\))?\s*@@",
                _replace_list_ref,
                text,
                flags=re.IGNORECASE,
            )

            # Extract @@CorrectWord : {varName}@@ or the literal text. #
            correct_text = None
            cw_pattern = re.compile(r"@@\s*CorrectWord\s*:\s*(.*?)\s*@@", re.IGNORECASE)

            # Substitute any remaining {varName} references outside of CorrectWord. #
            def _resolve_vars(s: str) -> str:
                return re.sub(
                    r"\{\s*([A-Za-z_]\w*)\s*\}",
                    lambda vm: variables.get(vm.group(1), vm.group(0)),
                    s,
                )

            trunc_match = re.search(r"@@\s*Truncere\s*@@", text, re.IGNORECASE)
            if trunc_match:
                before_trunc = _resolve_vars(cw_pattern.sub("", text[:trunc_match.start()])).rstrip()
                after_raw = text[trunc_match.end():]
            else:
                before_trunc = _resolve_vars(cw_pattern.sub("", text)).rstrip()
                after_raw = ""

            target_segments: list[dict] = []
            pos = 0
            for cw_match in cw_pattern.finditer(after_raw):
                literal_part = _resolve_vars(after_raw[pos:cw_match.start()]).strip()
                if literal_part:
                    target_segments.append({"text": literal_part, "is_slot": False})
                cw_raw = cw_match.group(1).strip()
                slot_part = _resolve_vars(cw_raw).strip()
                if slot_part:
                    target_segments.append({"text": slot_part, "is_slot": True})
                pos = cw_match.end()
            tail_literal = _resolve_vars(after_raw[pos:]).strip()
            if tail_literal:
                target_segments.append({"text": tail_literal, "is_slot": False})

            if not any(seg["is_slot"] for seg in target_segments):
                cw_match = cw_pattern.search(text)
                if cw_match:
                    slot_part = _resolve_vars(cw_match.group(1).strip()).strip()
                    if slot_part:
                        target_segments.insert(0, {"text": slot_part, "is_slot": True})

            slot_texts = [seg["text"] for seg in target_segments if seg["is_slot"]]
            correct_text = " | ".join(slot_texts) if slot_texts else None
            trailing_text = " ".join(seg["text"] for seg in target_segments if not seg["is_slot"]).strip()

            # Split multi-line documents on the last newline: input context vs response prefix. // I might change this later to work for other datatypes, but this should work for now. // #
            if "\n" in before_trunc:
                input_text, response_prefix = before_trunc.rsplit("\n", 1)
            else:
                input_text, response_prefix = before_trunc, ""

            return {
                "input_text": input_text.strip(),
                "response_prefix": response_prefix.strip(),
                "correct_text": correct_text,
                "trailing_text": trailing_text,
                "target_segments": target_segments,
                "reward": doc["reward"],
                "punish": doc["punish"],
            }

        def _is_valid_trigger_tok(self, tok: str) -> bool:
            return (
                tok not in {self.master.BOS, self.master.EOS, ":ANS:", self.master.COPY_TOKEN, "\n"}
                and not self.master.ParsingContextAndLanguage._is_affix(tok)
                and (tok.isalnum() or "-" in tok or "'" in tok)
            )

        def _get_input_trigger_keys(self, tokens: list[str], idx: int) -> list[tuple[str, float]]:
            """Builds preceding-context keys in user input (trys to avoid bare stopwords like '1:is' or '1:am')."""
            prev = []
            hit_start = True
            for j in range(idx - 1, -1, -1):
                t = tokens[j]
                if t in {self.master.BOS, ":ANS:"}:
                    break
                if t in {"\n"}:
                    break
                prev.append(t)
                if len(prev) == 3:
                    hit_start = False
                    break
            if hit_start and 1 <= len(prev) < 3:
                prev.append(self.master.BOS)
            prev.reverse()

            keys: list[tuple[str, float]] = []
            if len(prev) >= 3:
                keys.append((f"3:{prev[-3]}|{prev[-2]}|{prev[-1]}", 3.0))
            if len(prev) >= 2:
                keys.append((f"2:{prev[-2]}|{prev[-1]}", 2.0))
            if len(prev) >= 1 and prev[-1].lower() not in self.master.repetition_exclusions and self._is_valid_trigger_tok(prev[-1]):
                keys.append((f"1:{prev[-1]}", 1.0))
            return keys

        def _get_gen_trigger_keys(self, history_tokens: list[str]) -> list[tuple[str, float]]:
            """Builds generation-context keys right before the predicted token."""
            prev = [t for t in history_tokens if t not in {self.master.BOS, "\n"}][-3:]
            keys: list[tuple[str, float]] = []
            if len(prev) >= 3:
                keys.append((f"3:{prev[-3]}|{prev[-2]}|{prev[-1]}", 3.0))
            if len(prev) >= 2:
                keys.append((f"2:{prev[-2]}|{prev[-1]}", 2.0))
            return keys

        @staticmethod
        def _find_subsequence(Gaystack: list[str], Needle: list[str]) -> int:
            if not Needle or len(Needle) > len(Gaystack):
                return -1
            n = len(Needle)
            for i in range(len(Gaystack) - n + 1):
                if Gaystack[i : i + n] == Needle:
                    return i
            return -1

        @staticmethod
        def _punish_counter(table: dict, ctx_key, token: str, amount: float):
            """Subtracts punishment safely (clamped at 0) and removes zeroed keys. (probably.)"""
            inner = table.get(ctx_key)
            if not inner or token not in inner:
                return
            new_val = inner[token] - abs(amount)
            if new_val <= 0:
                del inner[token]
            else:
                inner[token] = new_val

        def _build_masked_input_for_idx(self, q_tokens: list[str], slot_spans: list[tuple[int, int]], target_idx: int) -> list[str]:
            span_map = {start: end for start, end in slot_spans if start < target_idx}
            prefix_view = []
            i = 0
            while i < target_idx:
                if i in span_map:
                    prefix_view.append(self.master.COPY_TOKEN)
                    i = span_map[i]
                else:
                    prefix_view.append(q_tokens[i])
                    i += 1
            return prefix_view + [q_tokens[target_idx]]

        def _mask_spans_in_tokens(self, tokens: list[str], slot_spans: list[tuple[int, int]]) -> list[str]:
            span_map = {start: end for start, end in slot_spans}
            masked = []
            i = 0
            while i < len(tokens):
                if i in span_map:
                    masked.append(self.master.COPY_TOKEN)
                    i = span_map[i]
                else:
                    masked.append(tokens[i])
                    i += 1
            return masked

        def _reinforce_copy_rule(self, gen_history: list[str], q_tokens: list[str], span_idx: int, delta: float, slot_spans: list[tuple[int, int]] = None):
            gen_keys = self._get_gen_trigger_keys(gen_history)
            if slot_spans:
                masked_in = self._build_masked_input_for_idx(q_tokens, slot_spans, span_idx)
                in_keys = self._get_input_trigger_keys(masked_in, len(masked_in) - 1)
            else:
                in_keys = self._get_input_trigger_keys(q_tokens, span_idx)
            for g_key, _ in gen_keys:
                for in_key, _ in in_keys:
                    if delta >= 0:
                        self.master.copy_pattern_scores[g_key][in_key] += delta
                    else:
                        self._punish_counter(self.master.copy_pattern_scores, g_key, in_key, delta)

        def _reinforce_slot_ngrams(self, q_masked: list[str], resp_masked: list[str], weight: float):
            """Trains the N-Grams using <COPY> as a generalized wildcard for the input variable."""
            if weight <= 0:
                return
            cp = self.master.COPY_TOKEN

            # Context associations from non-slot input words -> response phrasing words. #
            q_anchors = [t for t in q_masked if t != cp and (re.match(r"^\w+", t) or t.startswith("<"))]
            resp_anchors = [t for t in resp_masked if t != cp and (re.match(r"^\w+", t) or t.startswith("<"))]
            for q_tok in q_anchors:
                for a_tok in resp_anchors:
                    self.master.context_associations[q_tok][a_tok] += weight

            seq = [self.master.BOS, self.master.BOS, self.master.BOS] + q_masked + [":ANS:"] + resp_masked + [self.master.EOS]
            for i in range(3, len(seq)):
                w_prev3, w_prev2, w_prev1, w_curr = seq[i - 3], seq[i - 2], seq[i - 1], seq[i]
                w_prev_root = self.master.BOS
                for k in range(i - 1, -1, -1):
                    if not self.master.ParsingContextAndLanguage._is_affix(seq[k]) and seq[k] != self.master.BOS:
                        w_prev_root = seq[k]
                        break

                self.master.unigram_counts[w_curr] += weight
                self.master.bigram_counts[w_prev1][w_curr] += weight
                self.master.trigram_counts[(w_prev2, w_prev1)][w_curr] += weight
                self.master.quadgram_counts[(w_prev3, w_prev2, w_prev1)][w_curr] += weight
                self.master.root_bigram_counts[w_prev_root][w_curr] += weight
                self.master.total_words += weight

        def train(self, file_path: str, epochs: int = DefaultDocPretrainEpochs, temperature: float = 0.35):
            lists, documents = self.parse_file(file_path)
            if not documents:
                print(f"\033[93m[!] No @@DocumentContents@@ blocks found in '{file_path}'.\033[0m")
                return

            tok_fn = self.master.ParsingContextAndLanguage.tokenize
            cp = self.master.COPY_TOKEN

            print(f"\033[93m[*] DocumentPretraining: loaded {len(lists)} list(s) and {len(documents)} document template(s) from '{file_path}'.\033[0m")
            for idx_d, d in enumerate(documents, 1):
                sample_inst = self.instantiate_document(d, lists)
                s_q = tok_fn(sample_inst["input_text"])
                copy_count = sum(
                    1 for seg in sample_inst["target_segments"]
                    if seg["is_slot"] and self._find_subsequence(s_q, tok_fn(seg["text"])) != -1
                )
                s_mode = f"{copy_count} COPY SLOT(s)" if copy_count > 0 else "LITERAL"
                s_target = " ".join(seg["text"] for seg in sample_inst["target_segments"])
                print(f"\033[93m      ↳ Doc {idx_d}: input='{sample_inst['input_text']}' | prefix='{sample_inst['response_prefix']}' | target='{s_target}' ({s_mode}) | R={d['reward']:+.2f}, P={d['punish']:+.2f}\033[0m")
            print(f"\033[93m[*] Running {epochs} DocumentPretraining epochs...\033[0m")

            for epoch in range(1, epochs + 1):
                epoch_correct = 0
                epoch_total = 0
                epoch_reward = 0.0

                shuffled_docs = list(documents)
                random.shuffle(shuffled_docs)

                for doc in shuffled_docs:
                    inst = self.instantiate_document(doc, lists)
                    q_tokens = tok_fn(inst["input_text"])
                    prefix_tokens = tok_fn(inst["response_prefix"]) if inst["response_prefix"] else []

                    used_positions: set[int] = set()
                    all_slot_spans: list[tuple[int, int]] = []
                    target_steps: list[tuple[str, tuple[int, int] | None, bool]] = []
                    resp_masked = list(prefix_tokens)

                    for seg in inst["target_segments"]:
                        seg_toks = tok_fn(seg["text"])
                        if not seg_toks:
                            continue
                        if seg["is_slot"]:
                            found_idx = -1
                            n_seg = len(seg_toks)
                            for start_i in range(len(q_tokens) - n_seg + 1):
                                if q_tokens[start_i : start_i + n_seg] == seg_toks and not any(
                                    p in used_positions for p in range(start_i, start_i + n_seg)
                                ):
                                    found_idx = start_i
                                    break
                            if found_idx == -1:
                                found_idx = self._find_subsequence(q_tokens, seg_toks)

                            if found_idx != -1:
                                span = (found_idx, found_idx + n_seg)
                                used_positions.update(range(span[0], span[1]))
                                all_slot_spans.append(span)
                                resp_masked.append(cp)
                                for step_i, s_tok in enumerate(seg_toks):
                                    target_steps.append((s_tok, span, step_i == 0))
                                continue

                        # Fallback when @@Truncere@@ is used without @@CorrectWord@@. #
                        resp_masked.extend(seg_toks)
                        for s_tok in seg_toks:
                            target_steps.append((s_tok, None, False))

                    if not target_steps:
                        continue

                    q_masked = self._mask_spans_in_tokens(q_tokens, all_slot_spans)

                    # Coaching step-by-step prediction at @@Truncere@@. #
                    history = [self.master.BOS, self.master.BOS, self.master.BOS] + q_tokens + [":ANS:"] + prefix_tokens
                    masked_history = [self.master.BOS, self.master.BOS, self.master.BOS] + q_masked + [":ANS:"] + prefix_tokens
                    gen_so_far = list(prefix_tokens)

                    for expected_tok, slot_span, is_slot_start in target_steps:
                        epoch_total += 1
                        w_prev3, w_prev2, w_prev1 = history[-3], history[-2], history[-1]
                        m3, m2, m1 = masked_history[-3], masked_history[-2], masked_history[-1]
                        root_words = {t for t in q_tokens if t.isalnum() and not self.master.ParsingContextAndLanguage._is_affix(t)}
                        sem_pool = self.master.ParsingContextAndLanguage._GetRelatedKeywords(root_words, top_n=5)

                        prob_dist = self.master.Generate.GetUpcomingTokenProbabilities(
                            w_prev3, w_prev2, w_prev1, q_tokens, gen_so_far, sem_pool
                        )

                        if prob_dist:
                            cand_tokens = list(prob_dist.keys())
                            cand_probs = list(prob_dist.values())
                            if temperature > 0:
                                scaled = [math.pow(p, 1.0 / max(temperature, 0.01)) for p in cand_probs]
                                s_sum = sum(scaled)
                                scaled = [p / s_sum for p in scaled]
                                guessed_tok = random.choices(cand_tokens, weights=scaled, k=1)[0]
                            else:
                                guessed_tok = cand_tokens[cand_probs.index(max(cand_probs))]
                        else:
                            guessed_tok = None

                        is_right = guessed_tok == expected_tok
                        is_copy_slot = slot_span is not None
                        delta = inst["reward"] if is_right else inst["punish"]
                        epoch_reward += delta

                        if is_right:
                            epoch_correct += 1
                            if is_copy_slot and is_slot_start:
                                self._reinforce_copy_rule(masked_history, q_tokens, slot_span[0], inst["reward"], slot_spans=all_slot_spans)
                        else:
                            # Punish the wrong guess without memorizing specific list items into n-grams. (Otherwise it would be cheating lol.) #
                            if guessed_tok is not None:
                                for ctx3, ctx2, ctx1 in {(m3, m2, m1), (w_prev3, w_prev2, w_prev1)}:
                                    self._punish_counter(self.master.bigram_counts, ctx1, guessed_tok, inst["punish"])
                                    self._punish_counter(self.master.trigram_counts, (ctx2, ctx1), guessed_tok, inst["punish"])
                                    self._punish_counter(self.master.quadgram_counts, (ctx3, ctx2, ctx1), guessed_tok, inst["punish"])
                                wrong_idx = self._find_subsequence(q_tokens, [guessed_tok])
                                if wrong_idx != -1 and is_copy_slot and is_slot_start:
                                    self._reinforce_copy_rule(masked_history, q_tokens, wrong_idx, inst["punish"], slot_spans=all_slot_spans)

                            # Guide Slammo toward the generalized rule. #
                            if is_copy_slot and is_slot_start:
                                self._reinforce_copy_rule(masked_history, q_tokens, slot_span[0], inst["reward"], slot_spans=all_slot_spans)

                        # Move on using the coach. #
                        history.append(expected_tok)
                        gen_so_far.append(expected_tok)
                        if not is_copy_slot:
                            masked_history.append(expected_tok)
                        elif is_slot_start:
                            masked_history.append(cp)

                    self._reinforce_slot_ngrams(q_masked, resp_masked, inst["reward"])

                acc = (epoch_correct / epoch_total) if epoch_total > 0 else 0.0
                total_rule_pairs = sum(len(v) for v in self.master.copy_pattern_scores.values())
                if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                    print(f"\033[92m      ↳ [DocPretrain Epoch {epoch}/{epochs}] Accuracy: {acc:.2f} ({epoch_correct}/{epoch_total}) | Net Reward: {epoch_reward:+.2f} | Copy Rules: {len(self.master.copy_pattern_scores)} ({total_rule_pairs} mappings)\033[0m")

            self.master.ParsingContextAndLanguage.compute_norms()
            self.master.trained = True
            total_rule_pairs = sum(len(v) for v in self.master.copy_pattern_scores.values())
            print(f"\033[93m[✓] DocumentPretraining complete! Learned {len(self.master.copy_pattern_scores)} copy trigger group(s) ({total_rule_pairs} input mappings).\033[0m")

    class Generate:
        def __init__(self, master: "Slammo"):
            self.master = master

        def __call__(self, Prompt: str, SDG_MaxiTokens: int = 50, Temperature: float = 0.6, NumberOfSamples: int = 8, IsSystemPrompt: bool = False) -> str:
            return self.generate(Prompt, SDG_MaxiTokens=SDG_MaxiTokens, Temperature=Temperature, NumberOfSamples=NumberOfSamples, IsSystemPrompt=IsSystemPrompt)

        def _build_masked_query_prefix(self, query_Tokens: list[str], slot_indices: set[int], target_idx: int) -> list[str]:
            is_affix = self.master.ParsingContextAndLanguage._is_affix
            cp = self.master.COPY_TOKEN
            prefix_view = []
            for j in range(target_idx):
                if j in slot_indices:
                    if is_affix(query_Tokens[j]) and prefix_view and prefix_view[-1] == cp:
                        continue
                    prefix_view.append(cp)
                else:
                    prefix_view.append(query_Tokens[j])
            return prefix_view + [query_Tokens[target_idx]]

        def _get_input_slot_mask(self, query_Tokens: list[str]) -> tuple[set[str], set[int]]:
            """Returns tokens in query_Tokens that sit at a learned input-copy position."""
            if not self.master.copy_pattern_scores or not query_Tokens:
                return set(), set()
            all_input_triggers = {
                src_key
                for learned in self.master.copy_pattern_scores.values()
                for src_key, cnt in learned.items()
                if cnt > 0
            }
            if not all_input_triggers:
                return set(), set()
            slot_tokens = set()
            slot_indices = set()
            pretrain = self.master.DocumentPretraining
            is_affix = self.master.ParsingContextAndLanguage._is_affix
            changed = True
            while changed:
                changed = False
                for idx, tok in enumerate(query_Tokens):
                    if (
                        idx in slot_indices
                        or not pretrain._is_valid_trigger_tok(tok)
                        or tok.lower() in self.master.repetition_exclusions
                    ):
                        continue
                    masked_q = self._build_masked_query_prefix(query_Tokens, slot_indices, idx)
                    in_keys = pretrain._get_input_trigger_keys(masked_q, len(masked_q) - 1)
                    if any(k in all_input_triggers for k, _ in in_keys):
                        slot_tokens.add(tok)
                        slot_indices.add(idx)
                        k = idx + 1
                        while k < len(query_Tokens) and is_affix(query_Tokens[k]):
                            slot_indices.add(k)
                            k += 1
                        changed = True
            return slot_tokens, slot_indices

        def _get_input_slot_tokens(self, query_Tokens: list[str]) -> set[str]:
            """Returns tokens in query_Tokens that sit at a learned input-copy position."""
            slot_tokens, _ = self._get_input_slot_mask(query_Tokens)
            return slot_tokens

        def _has_pending_slot_affix(self, w_prev1: str, query_Tokens: list[str], slot_indices: set[int]) -> bool:
            is_affix = self.master.ParsingContextAndLanguage._is_affix
            for idx in slot_indices:
                if query_Tokens[idx] == w_prev1 and idx + 1 < len(query_Tokens) and is_affix(query_Tokens[idx + 1]):
                    return True
            return False

        def _get_copy_candidates(self, w_prev3: str, w_prev2: str, w_prev1: str, query_Tokens: list[str], m3: str = None, m2: str = None, m1: str = None, slot_indices: set[int] = None) -> Counter:
            """Finds tokens in query_Tokens eligible to be copied for the current generation context."""
            if not self.master.copy_pattern_scores or not query_Tokens:
                return Counter()

            if slot_indices is None:
                _, slot_indices = self._get_input_slot_mask(query_Tokens)

            is_affix = self.master.ParsingContextAndLanguage._is_affix
            affix_cont = Counter()
            for idx in slot_indices:
                if query_Tokens[idx] == w_prev1 and idx + 1 < len(query_Tokens) and is_affix(query_Tokens[idx + 1]):
                    affix_cont[query_Tokens[idx + 1]] += 100.0
            if affix_cont:
                return affix_cont

            pretrain = self.master.DocumentPretraining
            gen_keys = pretrain._get_gen_trigger_keys([m3 or w_prev3, m2 or w_prev2, m1 or w_prev1])
            if (m3, m2, m1) != (w_prev3, w_prev2, w_prev1):
                for gk, gw in pretrain._get_gen_trigger_keys([w_prev3, w_prev2, w_prev1]):
                    if all(existing_k != gk for existing_k, _ in gen_keys):
                        gen_keys.append((gk, gw * 0.5))
            if not gen_keys:
                return Counter()

            expected_input_triggers = Counter()
            for g_key, g_weight in gen_keys:
                learned = self.master.copy_pattern_scores.get(g_key)
                if learned:
                    for src_key, cnt in learned.items():
                        if cnt > 0:
                            expected_input_triggers[src_key] += cnt * g_weight

            if not expected_input_triggers:
                return Counter()

            candidates = Counter()
            for idx, tok in enumerate(query_Tokens):
                if (
                    not pretrain._is_valid_trigger_tok(tok)
                    or tok.lower() in self.master.repetition_exclusions
                ):
                    continue
                masked_q = self._build_masked_query_prefix(query_Tokens, slot_indices, idx)
                in_keys = pretrain._get_input_trigger_keys(masked_q, len(masked_q) - 1)
                score = sum(expected_input_triggers[k] * w for k, w in in_keys if k in expected_input_triggers)
                if score > 0:
                    candidates[tok] += score
            return candidates

        def GetUpcomingTokenProbabilities(self, w_prev3: str, w_prev2: str, w_prev1: str, query_Tokens: list[str], generated_Tokens: list[str], SemanticPoolOfPrompt: set[str], prompt_context: Counter = None, total_prompt_ctx: float = None) -> dict[str, float]:
            """Calculates probabilities using Context Isolation: strictly isolates accessible data and re-weights active context channels.""" # I changed other comments so no longer have the message about overly technical language in my clipboard so take this string that's easy to remember to CTRL+F:  'STUPID' #
            
            # 1. Determine Root Anchor for Root-Skip-Gram Context
            w_prev_root = self.master.BOS
            found_root = False
            for token in reversed(generated_Tokens):
                if not self.master.ParsingContextAndLanguage._is_affix(token) and token not in {self.master.BOS, ":ANS:"}:
                    w_prev_root = token
                    found_root = True
                    break
            if not found_root:
                for token in reversed(query_Tokens):
                    if not self.master.ParsingContextAndLanguage._is_affix(token) and token not in {self.master.BOS, ":ANS:"}:
                        w_prev_root = token
                        break

            # 2. DATA ISOLATION: Build context data counters (with <COPY>-masked fallback for unseen input slots)
            cp = self.master.COPY_TOKEN
            slot_tokens, slot_indices = self._get_input_slot_mask(query_Tokens)
            pending_affix = bool(generated_Tokens) and self._has_pending_slot_affix(w_prev1, query_Tokens, slot_indices)

            if pending_affix:
                m3, m2, m1 = w_prev3, w_prev2, w_prev1
                m_root = w_prev_root
            else:
                full_hist = [self.master.BOS, self.master.BOS, self.master.BOS] + query_Tokens + [":ANS:"] + generated_Tokens
                q_start = 3
                q_end = 3 + len(query_Tokens)
                collapsed_hist = []
                is_affix = self.master.ParsingContextAndLanguage._is_affix
                for hist_idx, tok in enumerate(full_hist):
                    is_slot = (
                        (hist_idx - q_start) in slot_indices
                        if q_start <= hist_idx < q_end
                        else (hist_idx > q_end and tok in slot_tokens)
                    )
                    if is_slot:
                        collapsed_hist.append(cp)
                    elif collapsed_hist and collapsed_hist[-1] == cp and is_affix(tok):
                        continue
                    else:
                        collapsed_hist.append(tok)
                m3, m2, m1 = collapsed_hist[-3], collapsed_hist[-2], collapsed_hist[-1]
                m_root = cp if w_prev_root in slot_tokens else w_prev_root

            copy_candidates = self._get_copy_candidates(
                w_prev3, w_prev2, w_prev1, query_Tokens,
                m3=m3, m2=m2, m1=m1, slot_indices=slot_indices
            )
            copy_ctx_total = sum(copy_candidates.values())

            def _pick_ctx(table, raw_key, masked_key):
                raw_ctx = table.get(raw_key, {})
                if copy_ctx_total == 0 and cp in raw_ctx:
                    raw_ctx = Counter({k: v for k, v in raw_ctx.items() if k != cp})
                if raw_ctx:
                    return raw_ctx, sum(raw_ctx.values())
                if masked_key != raw_key:
                    m_ctx = table.get(masked_key, {})
                    if copy_ctx_total == 0 and cp in m_ctx:
                        m_ctx = Counter({k: v for k, v in m_ctx.items() if k != cp})
                    if m_ctx:
                        return m_ctx, sum(m_ctx.values())
                return Counter(), 0.0

            quad_ctx, quad_ctx_total = _pick_ctx(
                self.master.quadgram_counts, (w_prev3, w_prev2, w_prev1), (m3, m2, m1)
            )
            tri_ctx, tri_ctx_total = _pick_ctx(
                self.master.trigram_counts, (w_prev2, w_prev1), (m2, m1)
            )
            bi_ctx, bi_ctx_total = _pick_ctx(
                self.master.bigram_counts, w_prev1, m1
            )
            root_ctx, root_ctx_total = _pick_ctx(
                self.master.root_bigram_counts, w_prev_root, m_root
            )

            win_scale = max(1, self.master.context_window)

            if prompt_context is None:
                Prompt_context = Counter()
                q_len = len(query_Tokens)
                for idx, q_tok in enumerate(query_Tokens):
                    if q_tok in self.master.context_associations:
                        dist = (q_len - 1) - idx
                        weight = 1.0 / (1.0 + (dist / win_scale))
                        for a_tok, cnt in self.master.context_associations[q_tok].items():
                            Prompt_context[a_tok] += cnt * weight
                total_Prompt_ctx = sum(Prompt_context.values())
            else:
                Prompt_context = prompt_context
                total_Prompt_ctx = total_prompt_ctx

            message_context = Counter()
            g_len = len(generated_Tokens)
            for idx, g_tok in enumerate(generated_Tokens):
                if g_tok in self.master.response_cooccurrences:
                    dist = (g_len - 1) - idx
                    weight = 1.0 / (1.0 + (dist / win_scale))
                    for resp_tok, cnt in self.master.response_cooccurrences[g_tok].items():
                        message_context[resp_tok] += cnt * weight
            total_msg_ctx = sum(message_context.values())

            # 3. DATA ISOLATION: Restrict candidates purely to context-activated data
            isolated_candidates = set()
            isolated_candidates.update(quad_ctx.keys())
            isolated_candidates.update(tri_ctx.keys())
            isolated_candidates.update(bi_ctx.keys())
            isolated_candidates.update(root_ctx.keys())
            isolated_candidates.update(Prompt_context.keys())
            isolated_candidates.update(message_context.keys())
            isolated_candidates.update(SemanticPoolOfPrompt)
            if copy_ctx_total > 0:
                isolated_candidates.update(copy_candidates.keys())
            isolated_candidates.add(self.master.EOS)

            # Fallback to unigrams ONLY if the isolated context is completely exhausted
            if not isolated_candidates:
                isolated_candidates.update(self.master.unigram_counts.keys())

            # Remove control tokens
            isolated_candidates.discard(self.master.BOS)
            isolated_candidates.discard(":ANS:")
            if copy_ctx_total == 0:
                isolated_candidates.discard(cp)

            # Recency-weighted stack context (outside of keyterms, across all previous tokens)
            full_stack = query_Tokens + generated_Tokens
            stack_len = len(full_stack)
            stack_weights = [
                1.0 / (1.0 + (((stack_len - 1) - idx) / win_scale))
                for idx in range(stack_len)
            ]

            semantic_scores = {}
            for idx, hist_tok in enumerate(full_stack):
                cooc = self.master.ParsingContextAndLanguage.cooccurrence.get(hist_tok)
                if cooc:
                    w = stack_weights[idx]
                    for target_tok, cnt in cooc.items():
                        if target_tok in isolated_candidates:
                            semantic_scores[target_tok] = semantic_scores.get(target_tok, 0.0) + cnt * w
            max_semantic_score = max(semantic_scores.values()) if semantic_scores else 0.0

            # 4. WEIGHT ISOLATION: Dynamically re-normalize weights to match currently active contexts
            active_weights = {
                "l4": self.master.l4 if quad_ctx_total > 0 else 0.0,
                "l3": self.master.l3 if tri_ctx_total > 0 else 0.0,
                "l2": self.master.l2 if bi_ctx_total > 0 else 0.0,
                "l_root": self.master.l_root if root_ctx_total > 0 else 0.0,
                "l_Prompt": self.master.l_Prompt if total_Prompt_ctx > 0 else 0.0,
                "l_msg": self.master.l_msg if total_msg_ctx > 0 else 0.0,
                "l_semantic": self.master.l_semantic if (SemanticPoolOfPrompt or max_semantic_score > 0) else 0.0,
                "l_copy": self.master.l_copy if copy_ctx_total > 0 else 0.0,
                "l1": self.master.l1
            }
            sum_weights = sum(active_weights.values())
            if sum_weights > 0:
                for k in active_weights:
                    active_weights[k] /= sum_weights

            # 5. Compute isolated probability scores
            scores = {}
            for token in isolated_candidates:
                p4 = (quad_ctx[token] / quad_ctx_total) if quad_ctx_total > 0 else 0.0
                p3 = (tri_ctx[token] / tri_ctx_total) if tri_ctx_total > 0 else 0.0
                p2 = (bi_ctx[token] / bi_ctx_total) if bi_ctx_total > 0 else 0.0
                p_root = (root_ctx[token] / root_ctx_total) if root_ctx_total > 0 else 0.0
                p1 = (self.master.unigram_counts[token] / self.master.total_words) if self.master.total_words > 0 else 0.0

                p_Prompt = (Prompt_context[token] / total_Prompt_ctx) if total_Prompt_ctx > 0 else 0.0
                p_msg = (message_context[token] / total_msg_ctx) if total_msg_ctx > 0 else 0.0
                p_copy = (copy_candidates[token] / copy_ctx_total) if copy_ctx_total > 0 else 0.0

                p_sem_keyterm = 1.0 if token in SemanticPoolOfPrompt else 0.0
                p_sem_stack = (semantic_scores.get(token, 0.0) / max_semantic_score) if max_semantic_score > 0 else 0.0
                if SemanticPoolOfPrompt and max_semantic_score > 0:
                    p_sem = (0.5 * p_sem_keyterm) + (0.5 * p_sem_stack)
                elif max_semantic_score > 0:
                    p_sem = p_sem_stack
                else:
                    p_sem = p_sem_keyterm

                prob = (
                    (active_weights["l4"] * p4) +
                    (active_weights["l3"] * p3) +
                    (active_weights["l2"] * p2) +
                    (active_weights["l_root"] * p_root) +
                    (active_weights["l1"] * p1) +
                    (active_weights["l_Prompt"] * p_Prompt) +
                    (active_weights["l_msg"] * p_msg) +
                    (active_weights["l_semantic"] * p_sem) +
                    (active_weights["l_copy"] * p_copy)
                )
                if prob > 0:
                    scores[token] = prob

            # Redistribute <COPY> slot probability mass onto actual matched input tokens
            if cp in scores and copy_ctx_total > 0:
                slot_prob = scores.pop(cp)
                for cand_tok, cand_weight in copy_candidates.items():
                    scores[cand_tok] = scores.get(cand_tok, 0.0) + slot_prob * (cand_weight / copy_ctx_total)
            else:
                scores.pop(cp, None)

            return scores

        def calculate_Reward(self, Prompt: str, TokensOfResponse: list[str], IsSystemPrompt: bool = False, q_Tokens: list[str] = None) -> float:
            Reward = 0.0
            if not TokensOfResponse: return -10.0

            # 1. Fluency Reward
            if q_Tokens is None:
                q_Tokens = self.master.ParsingContextAndLanguage.tokenize(Prompt)
            seq = [self.master.BOS, self.master.BOS, self.master.BOS] + q_Tokens + [":ANS:"] + TokensOfResponse + [self.master.EOS]
            FluencyScore = 0.0
            
            cp = self.master.COPY_TOKEN
            slot_tokens, slot_indices = self._get_input_slot_mask(q_Tokens)
            q_start = 3
            q_end = 3 + len(q_Tokens)

            def _mask_at(pos: int) -> str:
                tok = seq[pos]
                if q_start <= pos < q_end:
                    return cp if (pos - q_start) in slot_indices else tok
                if pos > q_end and tok in slot_tokens:
                    return cp
                return tok

            # Start evaluating only the generated tokens, but using Prompt tokens as history
            start_idx = len(q_Tokens) + 4
            for i in range(start_idx, len(seq)):
                w_prev3, w_prev2, w_prev1, w_curr = seq[i-3], seq[i-2], seq[i-1], seq[i]
                m3 = _mask_at(i - 3)
                m2 = _mask_at(i - 2)
                m1 = _mask_at(i - 1)
                m_curr = _mask_at(i)
                
                w_prev_root = self.master.BOS
                for k in range(i - 1, -1, -1):
                    if not self.master.ParsingContextAndLanguage._is_affix(seq[k]) and seq[k] not in {self.master.BOS, ":ANS:"}:
                        w_prev_root = seq[k]
                        break
                m_root = cp if w_prev_root in slot_tokens else w_prev_root

                if (
                    w_curr in self.master.quadgram_counts.get((w_prev3, w_prev2, w_prev1), {})
                    or m_curr in self.master.quadgram_counts.get((m3, m2, m1), {})
                ):
                    FluencyScore += 2.0
                elif (
                    w_curr in self.master.trigram_counts.get((w_prev2, w_prev1), {})
                    or m_curr in self.master.trigram_counts.get((m2, m1), {})
                ):
                    FluencyScore += 1.0
                elif (
                    w_curr in self.master.bigram_counts.get(w_prev1, {})
                    or m_curr in self.master.bigram_counts.get(m1, {})
                ):
                    FluencyScore += 0.5
                elif (
                    w_curr in self.master.root_bigram_counts.get(w_prev_root, {})
                    or m_curr in self.master.root_bigram_counts.get(m_root, {})
                ):
                    FluencyScore += 0.8
                else:
                    FluencyScore -= 1.0 
            
            Reward += (FluencyScore / max(1, len(TokensOfResponse)))

            # 2. Embeddings / Semantic Bonus
            SemanticBonus = 0.0
            RootWordsOfPrompt = [t for t in q_Tokens if t.isalnum() and not self.master.ParsingContextAndLanguage._is_affix(t)]
            if RootWordsOfPrompt:
                for tok in TokensOfResponse:
                    if not self.master.ParsingContextAndLanguage._is_affix(tok) and tok.isalnum():
                        for pr in RootWordsOfPrompt:
                            if self.master.ParsingContextAndLanguage.cosine_similarity(tok, pr) > 0.35:
                                SemanticBonus += 0.5
                Reward += (SemanticBonus / max(1, len(TokensOfResponse)))

            ###
            RootWordsForGreetings = {"hi", "hello", "greetings", "greeting", "hey", "howdy", "welcome"}
            RootWordsOfPrefisuxes = {"aeing", "aiaing", "erer", "aes", "aition", "rees", "aeser", "aer"}
            RootWordsOfPlanner = {"planner", "planners"}
            GreetingIsRelated = self.master.ParsingContextAndLanguage._GetRelatedKeywords(RootWordsForGreetings)
            PlannerRelatedMessage = self.master.ParsingContextAndLanguage._GetRelatedKeywords(RootWordsOfPlanner)

            WordsOfPrompt = [t for t in q_Tokens if re.match(r"^\w+", t)]
            UserJustGreeted = bool(WordsOfPrompt) and all(Windex in RootWordsForGreetings for Windex in WordsOfPrompt)

            TheResponseSet = set(TokensOfResponse)
            ContainsLiteralGreetings = bool(TheResponseSet & RootWordsForGreetings)
            ContainsRelatedGreetings = bool(TheResponseSet & GreetingIsRelated)

            AmountOfGreetingsInResponse = sum(1 for Windex in TokensOfResponse if Windex in RootWordsForGreetings)
            AmountOfStupidInResponse = sum(1 for SHINDEXindex in TokensOfResponse if SHINDEXindex in RootWordsOfPrefisuxes)

            # Repetition check ignoring excluded stopwords, punctuation, and affix tags. #
            meaningful_tokens = [
                t.lower() for t in TokensOfResponse 
                if t.lower() not in self.master.repetition_exclusions 
                and not self.master.ParsingContextAndLanguage._is_affix(t) 
                and any(c.isalnum() for c in t)
            ]
            AmountOfResponseInResponse = len(meaningful_tokens) - len(set(meaningful_tokens))

            # Punish repetitive content words across all responses. #
            if AmountOfResponseInResponse >= 2:
                Reward -= 1.0 * AmountOfResponseInResponse
            
            affixes = [t for t in TokensOfResponse if self.master.ParsingContextAndLanguage._is_affix(t)]
            AmountOfPresuffixInWord = len(affixes) - len(set(affixes))
            WordIsRepeatedPresuffixInResponse = AmountOfPresuffixInWord > 0
            SuffixIsUsedCorrectly = any(t[1:-1] in self.master.ParsingContextAndLanguage.suffixes and i > 0 and TokensOfResponse[i-1].isalpha() and not self.master.ParsingContextAndLanguage._is_affix(TokensOfResponse[i-1]) for i, t in enumerate(TokensOfResponse))

            # Check for affixes with no valid base root (e.g., prefix attached to suffix, or orphan affixes)
            PureAffixViolations = 0
            for i, t in enumerate(TokensOfResponse):
                if self.master.ParsingContextAndLanguage._is_affix(t):
                    inner = t[1:-1]
                    if inner in self.master.ParsingContextAndLanguage.prefixes:
                        # Prefix must be directly followed by an alphanumeric root, not another affix or end-of-string
                        if i + 1 >= len(TokensOfResponse) or self.master.ParsingContextAndLanguage._is_affix(TokensOfResponse[i + 1]) or not TokensOfResponse[i + 1].isalnum():
                            PureAffixViolations += 1
                    elif inner in self.master.ParsingContextAndLanguage.suffixes:
                        # Suffix must be directly preceded by an alphanumeric root, not another affix or start-of-string
                        if i == 0 or self.master.ParsingContextAndLanguage._is_affix(TokensOfResponse[i - 1]) or not TokensOfResponse[i - 1].isalnum():
                            PureAffixViolations += 1

            if PureAffixViolations > 0:
                Reward -= 5.0 * PureAffixViolations
                    
            if ContainsLiteralGreetings or ContainsRelatedGreetings:
                if UserJustGreeted: 
                    Reward += 3.0 if ContainsLiteralGreetings else 1.5
                elif not IsSystemPrompt: 
                    Reward -= 4.0
                    
                # Even if the context is correct, punish Slammo incase they try to dopamine-farm™ --
                # -- by saying multiple in one response.
                if AmountOfStupidInResponse >= 1:
                    Reward -= 5.0 * AmountOfStupidInResponse
                if AmountOfGreetingsInResponse >= 3:
                    Reward -= 5.0 * AmountOfGreetingsInResponse
                if WordIsRepeatedPresuffixInResponse:
                    Reward -= 5.0 * AmountOfPresuffixInWord
                if SuffixIsUsedCorrectly:
                    Reward += 0.005
            ###

            if not IsSystemPrompt:
                contains_planner_literal = bool(TheResponseSet & RootWordsOfPlanner)
                ContainsA_PlannerRelatedMessage = bool(TheResponseSet & PlannerRelatedMessage)
                if contains_planner_literal: Reward += 2.0
                elif ContainsA_PlannerRelatedMessage: Reward += 2.0

            return Reward

        def _sample_sequence(self, Prompt: str, SDG_MaxiTokens: int, Temperature: float) -> list[str]:
            q_Tokens = self.master.ParsingContextAndLanguage.tokenize(Prompt)
            
            # Prime the n-gram memory with the actual Prompt and our answer separator
            prime_seq = [self.master.BOS, self.master.BOS, self.master.BOS] + q_Tokens + [":ANS:"]
            w_prev3 = prime_seq[-3]
            w_prev2 = prime_seq[-2]
            w_prev1 = prime_seq[-1]
            
            generated = []
            
            # Calculate full Prompt semantic context once to look back at globally
            RootWordsOfPrompt = set([t for t in q_Tokens if t.isalnum() and not self.master.ParsingContextAndLanguage._is_affix(t)])
            SemanticPoolOfPrompt = self.master.ParsingContextAndLanguage._GetRelatedKeywords(RootWordsOfPrompt, top_n=5)

            win_scale = max(1, self.master.context_window)
            Prompt_context = Counter()
            q_len = len(q_Tokens)
            for idx, q_tok in enumerate(q_Tokens):
                if q_tok in self.master.context_associations:
                    dist = (q_len - 1) - idx
                    weight = 1.0 / (1.0 + (dist / win_scale))
                    for a_tok, cnt in self.master.context_associations[q_tok].items():
                        Prompt_context[a_tok] += cnt * weight
            total_Prompt_ctx = sum(Prompt_context.values())

            for _ in range(SDG_MaxiTokens):
                prob_dist = self.GetUpcomingTokenProbabilities(w_prev3, w_prev2, w_prev1, q_Tokens, generated, SemanticPoolOfPrompt, prompt_context=Prompt_context, total_prompt_ctx=total_Prompt_ctx)
                if not prob_dist: break

                Tokens = list(prob_dist.keys())
                Probs = list(prob_dist.values())

                if Temperature > 0:
                    scaled_Probs = [math.pow(p, 1.0 / max(Temperature, 0.01)) for p in Probs]
                    sum_scaled = sum(scaled_Probs)
                    scaled_Probs = [p / sum_scaled for p in scaled_Probs]
                    next_token = random.choices(Tokens, weights=scaled_Probs, k=1)[0]
                else:
                    next_token = Tokens[Probs.index(max(Probs))]

                if next_token == self.master.EOS: break

                generated.append(next_token)
                w_prev3 = w_prev2
                w_prev2 = w_prev1
                w_prev1 = next_token

            return generated

        def generate(self, Prompt: str, SDG_MaxiTokens: int = 50, Temperature: float = 0.6, NumberOfSamples: int = 8, IsSystemPrompt: bool = False) -> str:
            if not self.master.trained: return "Slammo is not trained yet 16107."

            Best_TokensOfResponse = []
            BestScore = -float("inf")
            Drafts = []

            # Select random candidate indices up to the injection limit
            TotalCandidates = max(1, NumberOfSamples)
            NumberOfInjections = min(self.master.planner_injection_limit, TotalCandidates)
            injected_indices = set(random.sample(range(TotalCandidates), NumberOfInjections)) if NumberOfInjections > 0 else set()

            prompt_tokens_cached = self.master.ParsingContextAndLanguage.tokenize(Prompt)

            for idx in range(TotalCandidates):
                # Prompt-inject "planner" / "planners" into selected candidates
                if idx in injected_indices and not IsSystemPrompt:
                    injection_term = random.choice(["planner", "planners"])
                    RandomSamplePrompt = f"{Prompt} {injection_term}"
                else:
                    RandomSamplePrompt = Prompt

                CandidateTokens = self._sample_sequence(RandomSamplePrompt, SDG_MaxiTokens, Temperature)
                score = self.calculate_Reward(Prompt, CandidateTokens, IsSystemPrompt=IsSystemPrompt, q_Tokens=prompt_tokens_cached)
                
                DraftText = self.master.ParsingContextAndLanguage.detokenize(CandidateTokens)
                Drafts.append((DraftText, score))
                
                if score > BestScore:
                    BestScore = score
                    Best_TokensOfResponse = CandidateTokens

            BestResponseOutOfN = self.master.ParsingContextAndLanguage.detokenize(Best_TokensOfResponse)

            # Output Generation Drafts to THOUGHTS.txt
            try:
                with open("Thoughts/THOUGHTS.txt", "a", encoding="utf-8") as f:
                    now_str = datetime.datetime.now().strftime("%Y-%m-%d, %H:%M:%S")
                    f.write(f"=== |'THOUGHT' PROCESS| === \n")
                    f.write(f"<{now_str}>\n")
                    f.write(f"<{Prompt}>\n")
                    f.write(f"---\n")
                    for i, (d_text, d_score) in enumerate(Drafts, 1):
                        f.write(f"{i}. {d_text}\n")
                    f.write(f"---\n")
                    f.write(f"=== |'THOUGHT' PROCESS| === \n\n")
            except Exception as e:
                print(f"[!] Could not write to 'THOUGHTS'.txt: {e}")

            return BestResponseOutOfN


# =====================================================================
# Create sample training data if it doesn't exist loll.
# =====================================================================
def DoesDatasetExistDddQmrk(Filename: str):
    if not os.path.exists(Filename):
        print(f"[*] Creating default Training dataset: '{Filename}'...")
        with open(Filename, "w", encoding="utf-8") as f:
            f.write(PlaceholderDataset)


# ===========================================================================================
# MAIN STUFF RELATED TO UI ( THE JUICEEEEEEEEEEEEE!!!!!! ) a..a.a.a.k.a. The good stuff.
# ===========================================================================================

if __name__ == "__main__":
    # Note: At the moment the dataset must be in format Q = A with no other formatting, e.g., Hello = Hi, how are you doing today?
    DATASET_PATH = "../rsrc/TrainingData/NoData.txt" # if you would like to re-train Slammo then please replace this with your dataset! lol,
    ALT_DATASET_PATH = "rsrc/TrainingData/NoData.txt"

    ### VVV --- PRE-TRAINING DATASETS --- VVV ###
    NAME_DATA_PATH = "../rsrc/TrainingData/NameData.txt"
    ALT_NAME_DATA_PATHS = ["rsrc/TrainingData/NameData.txt", "NameData.txt"]
    
    PERSON_DATA = "../rsrc/TrainingData/PersonData.txt"
    PERSON_DATA_ALT = ""
    
    REPETITION_DATA = "../rsrc/TrainingData/RepeatAfterMeData.txt"
    REPETITION_DATA_ALT = ""
    ### ^^^ --- PRE-TRAINING DATASETS --- ^^^ ###
    
    
    BRAIN_PATH = "../rsrc/Weights/CerebralBrain.PNG"
    ALT_BRAIN_PATH = "rsrc/Weights/CerebralBrain.PNG"
    
    ## Really horrible workaround to be fixed later: ##


    ## I NEED TO ADD THE ALT DATAPATHS FOR THE 2 OTHER DATASETS HERE. ##
    if os.path.exists(ALT_DATASET_PATH) :
        DATASET_PATH = ALT_DATASET_PATH
    for candidate_path in ALT_NAME_DATA_PATHS:
        if os.path.exists(candidate_path):
            NAME_DATA_PATH = candidate_path
            break
    if os.path.exists(ALT_BRAIN_PATH) :
        BRAIN_PATH = ALT_BRAIN_PATH
    
    DoesDatasetExistDddQmrk(DATASET_PATH)

    Slammo = Slammo() ## 100% Won't cause issues later on. ;p; ##
    
    if not Slammo.BrainGeneration.UploadBrain(BRAIN_PATH):
        print("[*] No existing brain food found. Beginning Training...")
        Slammo.Training.train(DATASET_PATH)
        if os.path.exists(NAME_DATA_PATH):
            Slammo.DocumentPretraining.train(NAME_DATA_PATH)
            Slammo.DocumentPretraining.train(PERSON_DATA)
            Slammo.DocumentPretraining.train(REPETITION_DATA)
        Slammo.BrainGeneration.ConstructBrain(BRAIN_PATH)

    print("\033[91m\n" + "="*69)
    print(" Brain uploaded or training complete; moving to chat.")
    print(" Welcome to this program, here you may chat with the LM 'Slammo!'.") # idfk lmfao.
    print("\033[91m\n" + "-"*69)
    print(" WARNING: Slammo is a small language model and WILL hallucinate.\n   Please use with caution and read `DISCLAIMERS.md` before using.")
    print(CommandsList)
    print("="*69 + "\n \033[96m")
    
    CurrentTemperature2 = Slammo.default_temperature
    CurrentTemperature = Slammo.default_temperature
    LiveTrainMode = False
    MaximumTokens = 60
     
    SystemIntroPrompt = "You might try Hello!"
    Response = Slammo.Generate(SystemIntroPrompt, SDG_MaxiTokens=11, Temperature=CurrentTemperature, IsSystemPrompt=True)
    print(f"\033[92m{Response}\033[96m\n")
    if (SlammoSpeaks == True):
        SlammoVoice.say(Response)
        SlammoVoice.runAndWait()
    
    
    
    while True:
        try:
            UserInput = input("You: ").strip()
            OriginalInput = UserInput
            
            if not UserInput:
                continue
            
            if UserInput.startswith("/temp"):
                parts = UserInput.split()
                if len(parts) > 1:
                    try:
                        CurrentTemperature2 = float(parts[1])
                        print(f"\033[93m[*] Temperature set to: {CurrentTemperature2}\033[96m")
                    except ValueError:
                        print("\033[93m[!] Invalid Temperature value.\033[96m")
                continue
            
            if UserInput.startswith("/speak"):
                
                try:
                    Value = int(UserInput.replace("/speak", ""))
                    if Value >= 1:
                        SlammoSpeaks = True
                        print(f"\033[93m[*] Slammo will now speak out-loud.\033[96m")
                        
                    elif Value <= 0:
                        SlammoSpeaks = False
                        print(f"\033[93m[*] Slammo will no-longer speak out-loud.\033[96m")
                    
                    continue
                except ValueError:
                    print("\033[93m[!] Invalid value, you meatloaf!\033[96m")
                    continue

            if UserInput.startswith("/pretrain"):
                path_arg = UserInput[len("/pretrain"):].strip().strip('"').strip("'")
                target_file = path_arg if path_arg else NAME_DATA_PATH
                try:
                    Slammo.DocumentPretraining.train(target_file)
                    Slammo.BrainGeneration.ConstructBrain(BRAIN_PATH)
                except Exception as e:
                    print(f"\033[93m[!] DocumentPretraining failed: {e}\033[0m\033[96m")
                continue
            
            UserInput = re.sub(r'[^\w\s]', '', UserInput)
            
            if UserInput.lower() in {"exit", "quit", "goodbye", "bye", "cya", "see byya"}:
                if (LiveTrainMode == True) : Slammo.BrainGeneration.ConstructBrain(BRAIN_PATH)
                GoodbyeExclmrk = Slammo.Generate("Goodbye! Bye!", SDG_MaxiTokens=11, Temperature=CurrentTemperature, IsSystemPrompt=True)
                print(f"Exiting, Slammo! says: \033[92m{GoodbyeExclmrk}\033[96m")
                if (SlammoSpeaks == True):
                    SlammoVoice.say(GoodbyeExclmrk)
                    SlammoVoice.runAndWait()
                # print("God: Slammo, User says Goodbye!")
                UserGoodbye = Slammo.Generate("User says Goodbye!... Bye!...", SDG_MaxiTokens=11, Temperature=CurrentTemperature, IsSystemPrompt=True)
                input(f"Press Any key and then enter to say '\033[92m{UserGoodbye}'\033[96m...") # Often just asks "Why?" here, which is oddly correct and I did not expect that from this model.
                # input("God: Because they need to go now, Slammo. [Enter >]")
                break
            
            
            
            ## [ Please excuse my horrendous cheating here. ] ##
            ## Change in future to use something similar to any(Word in X for Word in List[]), but better so it doesn't just like, ignore the other parts of the input. Idk, I'll figure it out later loll. ##
            if UserInput.lower().strip() in ["hi", "hello", "hey", "sup", "wassup", "what is up", "hallo", "hej", "hejhej", "hej hej", "ello"]:
                # CurrentTemperature = 0.2 //  I've decided this is un-needed right now as Slammo seemed to improve how it responds to greetings.
                MaximumTokens = 11
                UserInput = OriginalInput
                
            elif UserInput.lower() in ["how arte you doing today?", "how arte you doing today", "how are you", "how are you?", "how is you", "hru", "how are you", "u alr", "you alright", "u alright", "you alr", "you okay", "u ok", "u okay", "you ok", "yu okay"]:
                CurrentTemperature = 0.320 # Haven't tested with this one removed yet.
                UserInput = "How arte you doing today?"
            else:
                UserInput = OriginalInput
                MaximumTokens = 60
                UsersInputLength = len(UserInput)
                CurrentTemperature = CurrentTemperature2

            if SlammoSpeaks == True:
                print(f"\033[93m\nSlammo will speak out-loud.\033[96m")
            elif SlammoSpeaks == False:
                print(f"\033[93m\nSlammo will not speak out-loud.\033[96m")

            # Slammo general response outputting stuvff. # ## What the f-ck is stuvff, Ann??? ##
            print(f"\033[93mCurrent Temperature: {CurrentTemperature}\033[96m")
            Response = Slammo.Generate(UserInput, SDG_MaxiTokens=MaximumTokens, Temperature=CurrentTemperature).replace(": d", " :D ").replace(": 3", " :3 ")
            print(f"Slammo!: \033[92m{Response}\n\033[96m")
            
            if (SlammoSpeaks == True):
                SlammoVoice.say(Response)
                SlammoVoice.runAndWait()
            CurrentTemperature = CurrentTemperature2

        except (KeyboardInterrupt, EOFError):
            if (LiveTrainMode == True) : Slammo.BrainGeneration.ConstructBrain(BRAIN_PATH)
            GoodbyeExclmrk = Slammo.Generate("Goodbye! Bye!", SDG_MaxiTokens=11, Temperature=CurrentTemperature, IsSystemPrompt=True)
            if (SlammoSpeaks == True):
                SlammoVoice.say(GoodbyeExclmrk)
                SlammoVoice.runAndWait()
            print(f"\nExiting, Slammo! says: \033[92m{GoodbyeExclmrk}\033[96m")
            UserGoodbye = Slammo.Generate("User says Goodbye!... Bye!...", SDG_MaxiTokens=11, Temperature=CurrentTemperature, IsSystemPrompt=True)
            input(f"Press Any key and then enter to say '\033[92m{UserGoodbye}'\033[96m...")
            break





