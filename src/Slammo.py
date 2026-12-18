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
2. ~v1.1.5
3. pyinstaller.exe --onefile --windowed --icon="../icon/Slammo!Logo.ico" Slammo.py
4. // Added TTS, Added TTS toggle command, Added tracking/print statement indicator thingy, updated chat banner thing, updated tokenizer to handle ascii faces and quotes better.
'''

##### .END OF INTRO. ##### /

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

    - 3 - Bug fixesssssssssssssssz (And Slammo engine optimization / fixing oversights.) 
    
    - 4 - Code cleanup and commenting. (Kinda done, refactored file to be a _LITTLE BIT_ better, more Object-Orientated, but still lot's of issues with snake_case, clarity and stuff, And also with K.I.S.S.)

    - 5 - Holy crap, more commenting needs to be done here loll.
    
    - 6 - Add a Contributing-related document.

'''


### --- ###

# =====================================================================
# GLOBAL VARIABLES & CONFIGURATION SH-T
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
DefaultPlannerInjectionLimit = 2

# Interpolation weights balancing global (look-back) and local (grammar) context
DefaultL4 = 0.25          # Quadgram (Immediate Grammar)
DefaultL3 = 0.20          # Trigram
DefaultL2 = 0.10          # Bigram
DefaultLRoot = 0.10       # Root-Skip-Gram
DefaultL1 = 0.05          # Unigram
DefaultLPrompt = 0.12     # Entire User Prompt Literal Match
DefaultLMsg = 0.10        # Entire Generation History Match
DefaultLSemantic = 0.08   # Entire Prompt Semantic Embedding Match

# ARFL Tuning Globals
DefaultEpochs = 15
DefaultSampleSize = 10
DefaultTargetSimilarity = 0.70
DefaultTargetKeytermRatio = 0.80
DefaultScoreRestoreThresholder = 0.6
DefaultReward = 2.0
SlammoVoice = pyttsx3.init()
SlammoSpeaks = False

CommandsList = '''
 Commands:
 |- ('Exit', or a variation of 'goodbye' will quit. );
 |- ('/temp <float>' to tune the Temperature.       );
 |_ ('/speak <0-1>' to toggle the TTS mode.         );
'''


# =====================================================================
# Main class, (oh my God this is so much better than before loll).
# =====================================================================
class Slammo:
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

        self.context_associations = defaultdict(Counter)
        self.response_cooccurrences = defaultdict(Counter)
        
        self.BOS = "<BOS>"
        self.EOS = "<EOS>"
        self.total_words = 0
        self.trained = False
        self.default_temperature = 0.348

        # Headless OpenGL Compute Context (Standard Lib buffer packing)
        self.GLCompute = self.OpenGLAccelerator()

        # Nested class module instances
        self.ParsingContextAndLanguage = self.ParsingContextAndLanguage(self)
        self.BrainGeneration = self.BrainGeneration(self)
        self.Training = self.Training(self)
        self.Generate = self.Generate(self)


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

    '''
        In simple, one core part of the following class analyzes words that appear together frequently and associates them together,
        this helps with Slammo's generalization and grammar and sh-t,
        it helps because Slammo will now not see words as disconnected islands, but as a sort of "cloud" of association?
        (I'm not very good at explaining this.)
    '''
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
            clean_Tokens = [t for t in Tokens if t not in {":ANS:", "<BOS>", "<EOS>"}]
            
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

            buf = bytearray(b"SLMB\x01")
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
            if len(mv) < 21 or bytes(mv[:5]) != b"SLMB\x01":
                raise ValueError("Invalid or legacy brain format (expected SLMB v1).")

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

            return {
                "unigram_counts": unigram, "bigram_counts": bigram,
                "trigram_counts": trigram, "quadgram_counts": quadgram,
                "root_bigram_counts": root_bi, "context_associations": ctx_assoc,
                "response_cooccurrences": resp_cooc, "total_words": total_words,
                "embeddings_co": emb_co, "embeddings_norms": dict(emb_norms),
                "default_temperature": default_temperature,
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

                    # Print progress after every batch completed.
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



    class Generate:
        def __init__(self, master: "Slammo"):
            self.master = master

        def __call__(self, Prompt: str, SDG_MaxiTokens: int = 50, Temperature: float = 0.6, NumberOfSamples: int = 8, IsSystemPrompt: bool = False) -> str:
            return self.generate(Prompt, SDG_MaxiTokens=SDG_MaxiTokens, Temperature=Temperature, NumberOfSamples=NumberOfSamples, IsSystemPrompt=IsSystemPrompt)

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

            # 2. DATA ISOLATION: Build context data counters
            quad_ctx = self.master.quadgram_counts.get((w_prev3, w_prev2, w_prev1), {})
            tri_ctx = self.master.trigram_counts.get((w_prev2, w_prev1), {})
            bi_ctx = self.master.bigram_counts.get(w_prev1, {})
            root_ctx = self.master.root_bigram_counts.get(w_prev_root, {})

            quad_ctx_total = sum(quad_ctx.values())
            tri_ctx_total = sum(tri_ctx.values())
            bi_ctx_total = sum(bi_ctx.values())
            root_ctx_total = sum(root_ctx.values())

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
            isolated_candidates.add(self.master.EOS)

            # Fallback to unigrams ONLY if the isolated context is completely exhausted
            if not isolated_candidates:
                isolated_candidates.update(self.master.unigram_counts.keys())

            # Remove control tokens
            isolated_candidates.discard(self.master.BOS)
            isolated_candidates.discard(":ANS:")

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
                    (active_weights["l_semantic"] * p_sem)
                )
                if prob > 0:
                    scores[token] = prob

            return scores

        def calculate_Reward(self, Prompt: str, TokensOfResponse: list[str], IsSystemPrompt: bool = False, q_Tokens: list[str] = None) -> float:
            Reward = 0.0
            if not TokensOfResponse: return -10.0

            # 1. Fluency Reward
            if q_Tokens is None:
                q_Tokens = self.master.ParsingContextAndLanguage.tokenize(Prompt)
            seq = [self.master.BOS, self.master.BOS, self.master.BOS] + q_Tokens + [":ANS:"] + TokensOfResponse + [self.master.EOS]
            FluencyScore = 0.0
            
            # Start evaluating only the generated tokens, but using Prompt tokens as history
            start_idx = len(q_Tokens) + 4
            for i in range(start_idx, len(seq)):
                w_prev3, w_prev2, w_prev1, w_curr = seq[i-3], seq[i-2], seq[i-1], seq[i]
                
                w_prev_root = self.master.BOS
                for k in range(i - 1, -1, -1):
                    if not self.master.ParsingContextAndLanguage._is_affix(seq[k]) and seq[k] not in {self.master.BOS, ":ANS:"}:
                        w_prev_root = seq[k]
                        break

                if w_curr in self.master.quadgram_counts[(w_prev3, w_prev2, w_prev1)]: FluencyScore += 2.0
                elif w_curr in self.master.trigram_counts[(w_prev2, w_prev1)]: FluencyScore += 1.0
                elif w_curr in self.master.bigram_counts[w_prev1]: FluencyScore += 0.5
                elif w_curr in self.master.root_bigram_counts[w_prev_root]: FluencyScore += 0.8
                else: FluencyScore -= 1.0 
            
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

            # Repetition check ignoring excluded stopwords, punctuation, and affix tags
            meaningful_tokens = [
                t.lower() for t in TokensOfResponse 
                if t.lower() not in self.master.repetition_exclusions 
                and not self.master.ParsingContextAndLanguage._is_affix(t) 
                and any(c.isalnum() for c in t)
            ]
            AmountOfResponseInResponse = len(meaningful_tokens) - len(set(meaningful_tokens))

            # Punish repetitive content words across all responses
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
                if contains_planner_literal: Reward += 4.0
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
    DATASET_PATH = "../rsrc/TrainingData/TrainingData(conversations).txt" # if you would like to re-train Slammo then please replace this with your dataset! lol,
    ALT_DATASET_PATH = "rsrc/TrainingData/TrainingData(conversations).txt"
    BRAIN_PATH = "../rsrc/Weights/CerebralBrain.PNG"
    ALT_BRAIN_PATH = "rsrc/Weights/CerebralBrain.PNG"
    
    ## Really horrible workaround to be fixed later: ##
    
    if os.path.exists(ALT_DATASET_PATH) :
        DATASET_PATH = ALT_DATASET_PATH
    if os.path.exists(ALT_BRAIN_PATH) :
        BRAIN_PATH = ALT_BRAIN_PATH
    
    DoesDatasetExistDddQmrk(DATASET_PATH)

    Slammo = Slammo() ## 100% Won't cause issues later on. ;p; ##
    
    if not Slammo.BrainGeneration.UploadBrain(BRAIN_PATH):
        print("[*] No existing brain food found. Beginning Training...")
        Slammo.Training.train(DATASET_PATH)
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
                CurrentTemperature = 0.2
                MaximumTokens = 11
                UserInput = OriginalInput
                
            elif UserInput.lower() in ["how arte you doing today?", "how arte you doing today", "how are you", "how are you?", "how is you", "hru", "how are you", "u alr", "you alright", "u alright", "you alr", "you okay", "u ok", "u okay", "you ok", "yu okay"]:
                CurrentTemperature = 0.320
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
            print(f"\033[93mCurrent Adaptive Temperature: {CurrentTemperature}\033[96m")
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



