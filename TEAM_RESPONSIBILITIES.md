# Speech-to-Indian Sign Language (Speech-to-ISL) Translation System
## Engineering Team Responsibility Division & Technical System Architecture

**Document Version:** 2.0.0  
**Project Status:** Academic Deep Learning System Review & Demonstration  
**Target Audience:** University Faculty Review Board, Project Evaluators, and Engineering Team  

---

## 1. Project Overview and Objectives

### 1.1 Problem Statement
Communication between the Deaf and Hard-of-Hearing (DHH) community and the hearing population remains heavily constrained by the shortage of certified Indian Sign Language (ISL) interpreters. While automated speech-to-text systems exist, written spoken languages (such as English or Hindi) do not share syntax or morphological rules with ISL. ISL is a distinct, natural visual-spatial language with its own grammar, spatial reference frames, and non-manual markers. 

This project develops an automated, end-to-end **Speech-to-Indian Sign Language Translation System** that converts spoken English audio into continuous, syntactically valid ISL gloss sequences visualized via a real-time, interactive 3D humanoid avatar.

### 1.2 Core Technical Challenges
1. **Syntactic Divergence:** English adheres to Subject-Verb-Object (SVO) order with auxiliary verbs, prepositions, and inflections. ISL follows a Subject-Object-Verb (SOV) / Topic-Comment structure with WH-question particles positioned at the clause terminus, negation particles trailing predicates, and copulas/auxiliaries systematically omitted.
2. **Low-Resource Neural Machine Translation:** Bilingual speech/text-to-ISL parallel corpora are scarce. Deep Transformer architectures tend to overfit or produce repetitive degenerate output when trained on small corpora without extensive domain regularization.
3. **Skeletal Kinematics & 3D WebGL Rendering:** Translating discrete gloss tokens into natural signing requires precise anatomical coordinate frames (70+ skeletal bones), avoidance of self-intersection, frustum management for multi-scale armatures, and smooth temporal interpolation between discrete keyframes.
4. **End-to-End Orchestration & Latency:** Real-time speech acquisition, acoustic transcription, linguistic normalization, sequence prediction, and WebGL animation must operate reliably within a sub-second latency envelope.

---

## 2. System Architecture & End-to-End Pipeline

The system is organized into four modular, decoupled engineering subsystems connected via strict data contracts.

```mermaid
flowchart TD
    subgraph Audio_ASR ["Stage 1: Speech Processing (External Dependency)"]
        A["Spoken Audio Input\n(Microphone / WAV)"] --> B["Pretrained OpenAI Whisper ASR\n(whisper-base / tiny)"]
        B --> C["Raw Spoken English Transcript"]
    end

    subgraph Member1 ["Stage 2: Member 1 — Dataset & Linguistic Rule Engine"]
        C --> D["Text Normalization & Contraction Expansion\n(src/data/preprocessing.py)"]
        D --> E{"Translation Path"}
        E -->|"Rule-Based Baseline"| F["ISL Linguistic Grammar Engine\n(src/data/isl_grammar.py)\n- Stopword Pruning\n- SVO to SOV Inversion\n- WH-word & Negation Relocation"]
    end

    subgraph Member2 ["Stage 3: Member 2 — Neural Machine Translation"]
        E -->|"Neural Seq2Seq"| G["BiLSTM + Bahdanau Attention\n(src/models/pytorch_seq2seq.py)\nCheckpoint: isltranslate_bilstm_best.pt"]
        E -.->|"Comparative Model"| H["Transformer Seq2Seq\n(src/models/transformer_seq2seq.py)\nCheckpoint: isltranslate_transformer_best.pt"]
        G --> I["Sequence Post-Processing\n- Repetition Penalty\n- Unknown Token Fallback"]
        H --> I
    end

    subgraph Member3 ["Stage 4: Member 3 — 3D Avatar & Sign Kinematics"]
        F --> J["Ordered ISL Gloss Sequence\n['LIBRARY', 'WHERE']"]
        I --> J
        J --> K["Gesture Registry & Kinematic Solver\n(avatar/gestures_map.json)"]
        K --> L["Three.js WebGL Rendering Engine\n(avatar/threejs_viewer.html)\n- 70-Bone Mixamo Rig\n- Frustum Culling Override\n- Dynamic Camera Solver\n- Smoothstep Bone Interpolation"]
    end

    subgraph Member4 ["Stage 5: Member 4 — Full-Stack Integration & QA"]
        L --> M["Streamlit Interactive Web Application\n(app/app.py)"]
        M --> N["Automated Pytest Regression Suite\n(tests/ — 36 Test Cases Passing)"]
        M --> O["Live Research & Model Benchmarks Dashboard"]
    end
```

### 2.1 Interface Contracts Between Stages
- **ASR $\to$ Linguistic Preprocessing:** Raw audio bytes $\to$ UTF-8 string: `"Where is the library?"`.
- **Linguistic Preprocessing $\to$ Translation:** Normalized English string: `"where is the library"` $\to$ Token IDs / Cleansed string.
- **Translation Subsystems $\to$ Avatar Engine:** Validated Python List of uppercase ISL Gloss strings: `["LIBRARY", "WHERE"]`.
- **Avatar Engine $\to$ Browser Viewport:** JSON gesture keyframe payload with Euler rotation tuples `[x, y, z]` mapped to humanoid skeletal bone names (`mixamorigLeftForeArm`, `mixamorigRightHand`, etc.).

---

## 3. Revised Four-Member Responsibility Division & Workload Balance Rationale

### 3.1 Rationale for Restructuring
In the initial project setup, team responsibilities were unbalanced: one member was assigned solely to Speech-to-Text (STT). Because the team utilizes a pretrained OpenAI Whisper model as an external inference engine, dedicating an entire engineering role to a pre-trained wrapper did not constitute a defensible deep learning or software engineering contribution for a university capstone project.

The responsibilities have been restructured so that **every member owns a distinct, technically rigorous engineering pillar**:

| Member | Pillar Name | Primary Focus | Technical Rigor & Depth |
| :--- | :--- | :--- | :--- |
| **Member 1** | **Dataset Engineering & Rule-Based Translation** | Data pipelines, linguistic tokenization, vocabulary engineering, and rule-based grammar baseline. | Computational linguistics, SVO $\to$ SOV grammar transformation, lexical coverage optimization, dataset partitioning. |
| **Member 2** | **Deep Learning & Neural Translation** | BiLSTM + Bahdanau Attention, Transformer Seq2Seq, model checkpointing, loss functions, and comparative evaluation. | PyTorch model development, attention mechanism implementation, decoding strategies, hyperparameter tuning, empirical benchmark analysis. |
| **Member 3** | **3D Avatar, Computer Graphics & Sign Kinematics** | Humanoid skeletal rig, Three.js WebGL engine, Euler rotation kinematics, gesture mappings, and sign validation. | 3D computer graphics, matrix transforms, Euler/quaternion interpolation, WebGL camera projection, linguistic validation of signing space. |
| **Member 4** | **Full-Stack Integration, Application & Quality Assurance** | Streamlit application orchestration, pipeline glue code, automated test suite (36 tests), latency benchmarking, and deployment. | Software architecture, concurrent process management, end-to-end regression testing, cross-module contract validation, performance profiling. |

---

## 4. Detailed Member Responsibilities & Concrete Deliverables

---

### Member 1 — Dataset Engineering and Rule-Based ISL Translation
**Role:** Computational Linguist & Data Systems Engineer  
**Core Responsibility:** Own the data foundation, linguistic preprocessing, vocabulary indexing, and the rule-based English-to-ISL translation baseline.

#### Detailed Responsibilities:
1. **Dataset Ingestion & Cleaning:**
   - Ingested and preprocessed the `ISLTranslate.csv` dataset, extracting and validating **31,215 parallel English–ISL sentence pairs**.
   - Removed corrupted characters, non-ASCII anomalies, empty lines, and malformed alignments.
   - Built group-aware and split-generation scripts (`src/data/prepare_isltranslate.py`, `src/data/group_aware_splitting.py`) to prevent data leakage across train, validation, and test partitions.
2. **Linguistic Preprocessing & Tokenization:**
   - Designed English contraction expansion (e.g., `"can't"` $\to$ `"can not"`, `"what's"` $\to$ `"what is"`).
   - Constructed English-to-gloss vocabularies, handling special tokens (`<pad>`, `<unk>`, `<sos>`, `<eos>`).
   - Implemented stopword elimination targeting English copulas and auxiliary verbs (`is`, `am`, `are`, `the`, `a`, `an`, `did`, `has`, etc.) which have no lexical counterpart in ISL.
3. **Rule-Based ISL Grammar Engine:**
   - Authored `src/data/isl_grammar.py` and wrapped the engine in `src/translation/rule_engine.py`.
   - Implemented syntactic restructuring:
     - **WH-Movement:** Extracted question words (`WHERE`, `WHAT`, `WHEN`, `WHY`, `HOW`) and appended them to the clause terminus (e.g., *"Where is the hospital?"* $\to$ `['HOSPITAL', 'WHERE']`).
     - **Negation Relocation:** Moved negative markers (`not`, `never`, `cannot`) to the post-predicate position (`'NO'`).
     - **Pronoun Regularization:** Mapped subjective/possessive pronouns (`I`, `me`, `my`) $\to$ `'ME'`, (`you`, `your`) $\to$ `'YOU'`, (`we`, `us`, `our`) $\to$ `'WE'`.
     - **Compound Word Collapsing:** Mapped multi-word English concepts to atomic ISL glosses (e.g., `"railway station"` $\to$ `'RAILWAY_STATION'`, `"bus stop"` $\to$ `'BUS_STAND'`).
4. **Baseline Evaluation & Documentation:**
   - Evaluated the rule-based engine against reference glosses to establish benchmark metrics (Macro F1, Token Accuracy, BLEU-1).
   - Documented linguistic simplifications and documented where rule-based grammar fails on idiomatic or nested English clauses.

#### Concrete Deliverables:
- `src/data/isl_grammar.py` (Core ISL grammar rules and lexical dictionaries)
- `src/translation/rule_engine.py` (Object-oriented rule engine interface)
- `src/data/prepare_isltranslate.py` (Data distillation pipeline for 31,215 pairs)
- `src/data/preprocessing.py` & `src/data/dataset.py` (Dataset loaders and tokenizers)
- Dataset artifact: `data/isltranslate_processed/` containing verified train/val/test splits

---

### Member 2 — Deep Learning and Neural Translation
**Role:** Deep Learning & Neural Machine Translation Engineer  
**Core Responsibility:** Design, train, checkpoint, and comparatively evaluate deep sequence-to-sequence neural architectures for English-to-ISL translation.

#### Detailed Responsibilities:
1. **BiLSTM Encoder-Decoder with Bahdanau Additive Attention:**
   - Implemented `src/models/pytorch_seq2seq.py`: Bidirectional LSTM encoder capturing bidirectional context, coupled with an attention decoder computing alignment weights over encoder hidden states:
     $$\text{score}(s_i, h_j) = v_a^\top \tanh(W_a s_i + U_a h_j)$$
   - Integrated dropout regularization, embedding layers, and teacher forcing scheduling during training.
   - Successfully trained and checkpointed: `checkpoints/isltranslate_bilstm_best.pt` (**Validation Loss: 0.9534, Macro F1: 85.05%**).
2. **Transformer Seq2Seq Architecture:**
   - Implemented `src/models/transformer_seq2seq.py`: Multi-head self-attention encoder and autoregressive multi-head cross-attention decoder with sinusoidal positional encoding.
   - Evaluated Transformer performance on low-resource training data: `checkpoints/isltranslate_transformer_best.pt` (**Validation Loss: 5.1327, Macro F1: 43.19%**).
3. **Inference & Decoding Optimization:**
   - Implemented greedy and temperature-controlled decoding strategies.
   - Engineered repetition penalty mechanisms and consecutive duplicate suppression in `MultiTaskISLSystem` (`src/models/multitask_model.py`) to prevent infinite looping on `<pad>` or recurring glosses.
   - Designed dynamic rule-engine fallback when neural confidence is low or when tokens generate out-of-vocabulary anomalies.
4. **Empirical Benchmarking & Model Analysis:**
   - Conducted rigorous comparative experiments across Frequency Baselines, Rule-Based Baselines, BiLSTM + Attention, and Transformers.
   - Documented why BiLSTM outperforms Transformer on 31,215 sentence pairs (inductive bias of RNNs on compact datasets vs. data-hungry self-attention without pretraining).

#### Concrete Deliverables:
- `src/models/pytorch_seq2seq.py` (BiLSTM + Bahdanau Attention model)
- `src/models/transformer_seq2seq.py` (Multi-Head Attention Transformer model)
- `src/training/train_isltranslate_models.py` (Automated training, validation, and checkpointing harness)
- `checkpoints/isltranslate_bilstm_best.pt` & `checkpoints/isltranslate_transformer_best.pt` (Trained model weights)
- `src/evaluation/phase5_evaluator.py` & `src/evaluation/sequence_metrics.py` (Evaluation metric calculators)

---

### Member 3 — 3D Avatar, Computer Graphics, and Sign Kinematics
**Role:** 3D Graphics & Kinematic Animation Engineer  
**Core Responsibility:** Own the 3D humanoid avatar, Three.js WebGL graphics pipeline, skeletal kinematics, and sign-to-animation lexical mapping.

#### Detailed Responsibilities:
1. **Humanoid Skeletal Rig & WebGL Engine:**
   - Maintained and configured the 70-bone humanoid avatar (`avatar/models/humanoid_avatar.glb`) rigged according to Mixamo standard skeletal hierarchy.
   - Built the custom Three.js WebGL viewer (`avatar/threejs_viewer.html`) supporting high-DPI rendering, anti-aliasing, PBR materials, and three-point studio lighting (Key, Fill, and Rim lights).
2. **Kinematic Bug Fixes & Rendering Pipeline:**
   - **Bounding Box & Frustum Culling Override:** Diagnosed and resolved the invisible avatar bug caused by the 0.01-scale root `Armature` node tripping Three.js bounding box culling; enforced `child.frustumCulled = false` across all meshes.
   - **Dynamic Camera Solver:** Engineered `fitCameraToCharacter()` utilizing Box3 computation to automatically center the humanoid torso and head regardless of container dimensions.
   - **Anatomical Elbow Inversion Fix:** Corrected bone rotation conventions where right arm flexion requires positive Y-axis Euler rotation ($+y$) while left arm flexion requires negative Y-axis Euler rotation ($-y$), eliminating unnatural backward arm bends.
3. **Gesture Registry & Kinematic Animation:**
   - Authored `avatar/gestures_map.json` specifying joint Euler angle rotations across upper arms, forearms, wrists, and individual finger bones (Thumb, Index, Middle, Ring, Pinky).
   - Designed keyframe interpolation using smoothstep Hermite curves between neutral rest pose and target sign poses:
     $$S(t) = 3t^2 - 2t^3$$
   - Authored anatomically validated ISL signs: `HELLO`, `THANK_YOU`, `PLEASE`, `HELP`, `WHERE`, `TIME`, `ME`, `YOU`, `GOOD`, `BAD`, `WATER`, `FOOD`, `EMERGENCY`, `DOCTOR`, `TEACHER`, `LIBRARY`, `HOSPITAL`, `CLASSROOM`.
4. **Linguistic vs. Visual Validation:**
   - Maintained strict separation between animation smoothness (Hermite interpolation) and linguistic sign accuracy (handshape, palm orientation, location, and movement relative to the signing space).
   - Documented unsupported sign fallback behavior (finger-spelling or default gesture alerts).

#### Concrete Deliverables:
- `avatar/threejs_viewer.html` (Complete Three.js WebGL rendering and animation engine)
- `avatar/gestures_map.json` (Kinematic gesture registry with bone rotation vectors)
- `avatar/models/humanoid_avatar.glb` (3D rigged humanoid asset)
- Kinematics test suite: `tests/test_phase2_avatar.py` & `tests/test_phase7_ui_avatar.py`

---

### Member 4 — Full-Stack Integration, Application, and Quality Assurance
**Role:** Systems Architect & Full-Stack QA Engineer  
**Core Responsibility:** Integrate all subsystems into an interactive production application, orchestrate pipelines, manage data contracts, and maintain automated testing suites.

#### Detailed Responsibilities:
1. **Interactive Streamlit Application:**
   - Developed `app/app.py` and modular UI components (`app/components/`):
     - **Stage Studio Layout:** Prominent 3D avatar viewport (680px height, full-width responsive iframe).
     - **Multi-Modal Input Modes:** Live microphone audio recording, pre-recorded WAV upload, and direct text input.
     - **Gloss Playback Controller:** Dynamic sequence progression, sign timeline visualizer, and live sign badges.
     - **Model Performance & Lexicon Tabs:** Integrated metrics dashboard displaying training curves, loss comparisons, and interactive 3D lexicon previewer.
2. **End-to-End Pipeline Orchestration:**
   - Developed `src/inference/pipeline.py` (`SpeechToISLPipeline`):
     - Wrapped Whisper speech recognition (`src/speech/whisper_pipeline.py`) as an external dependency.
     - Wired normalized English tokens into Member 2's neural models with fallback to Member 1's rule engine.
     - Packaged translation outputs into timeline arrays consumed by Member 3's Three.js viewer.
3. **Comprehensive Automated Testing & QA Suite:**
   - Designed and maintained 36 automated unit and regression tests across 6 dedicated test modules:
     - `tests/test_phase1_speech.py`: Speech recognition loading and fallback audio validation.
     - `tests/test_phase2_avatar.py`: Avatar asset presence, Three.js HTML validity, and gesture keyframe formats.
     - `tests/test_phase4_translation.py`: Neural model forward passes, vocabulary alignment, and rule-engine edge cases.
     - `tests/test_phase5_integrity.py`: Dataset split integrity, vocabulary non-empty assertions, and metric calculations.
     - `tests/test_phase6_generalization.py`: Translation generalization on unseen complex sentences.
     - `tests/test_phase7_ui_avatar.py`: UI component responsiveness, iframe URL encoding, and end-to-end integration contracts.
4. **Performance & Latency Profiling:**
   - Benchmarked end-to-end latency: Audio ingestion $\to$ Whisper ASR ($\approx 420\text{ ms}$) $\to$ BiLSTM inference ($\approx 38\text{ ms}$) $\to$ WebGL rendering trigger ($\approx 15\text{ ms}$).
   - Authored system documentation, dependency definitions (`requirements.txt`), and deployment runbooks.

#### Concrete Deliverables:
- `app/app.py` & `app/components/` (Streamlit interactive application)
- `src/inference/pipeline.py` (Unified end-to-end inference pipeline)
- Complete testing suite: `tests/` (**36/36 tests passing in under 8 seconds**)
- Benchmark report: `reports/` and system verification artifacts

---

## 5. Concrete File and Module Ownership Matrix

| File / Directory Path | Primary Owner | Secondary Owner | Subsystem Description |
| :--- | :--- | :--- | :--- |
| `src/data/prepare_isltranslate.py` | **Member 1** | Member 2 | Preprocessing script distilling 31,215 pairs from raw CSV |
| `src/data/isl_grammar.py` | **Member 1** | Member 4 | Linguistic rule converter, SVO $\to$ SOV, WH/negation logic |
| `src/translation/rule_engine.py` | **Member 1** | Member 4 | Clean OOP rule-based translation interface |
| `src/data/preprocessing.py` | **Member 1** | Member 2 | Text cleaning, contraction mapping, regex normalization |
| `src/data/dataset.py`, `dataset_seed.py` | **Member 1** | Member 2 | PyTorch Dataset and DataLoader generators |
| `src/data/group_aware_splitting.py` | **Member 1** | Member 4 | Leakage-free train/validation/test splitting utility |
| `data/` (all subdirectories) | **Member 1** | Member 2 | Parallel datasets, vocabulary indices, split files |
| `src/models/pytorch_seq2seq.py` | **Member 2** | Member 4 | BiLSTM Encoder + Bahdanau Attention Seq2Seq model |
| `src/models/transformer_seq2seq.py` | **Member 2** | Member 4 | Multi-Head Attention Transformer Seq2Seq model |
| `src/models/multitask_model.py` | **Member 2** | Member 4 | Unified inference model with repetition penalty & fallback |
| `src/models/frequency_and_copy_baselines.py` | **Member 2** | Member 1 | Statistical baseline models for evaluation comparison |
| `src/training/train_isltranslate_models.py` | **Member 2** | Member 1 | Training, validation, and checkpointing execution harness |
| `src/training/losses.py` | **Member 2** | Member 4 | Cross-entropy loss with label smoothing and pad masking |
| `checkpoints/` (all model weights) | **Member 2** | Member 4 | Serialized PyTorch state dicts (`.pt` files) |
| `avatar/threejs_viewer.html` | **Member 3** | Member 4 | WebGL rendering loop, camera solver, bone interpolation |
| `avatar/gestures_map.json` | **Member 3** | Member 1 | Skeletal Euler angles and keyframe timing definitions |
| `avatar/models/humanoid_avatar.glb` | **Member 3** | Member 4 | Rigged 3D humanoid mesh asset |
| `scratch/` (WebGL test harnesses) | **Member 3** | Member 4 | Headless rendering inspection and camera snapshots |
| `app/app.py` | **Member 4** | Member 3 | Main Streamlit user interface application |
| `app/components/` | **Member 4** | Member 3 | Modular UI widgets, audio player, timeline component |
| `src/inference/pipeline.py` | **Member 4** | Member 2 | End-to-end `SpeechToISLPipeline` orchestrator |
| `src/speech/whisper_pipeline.py` | **Member 4** | Member 1 | External Whisper STT inference integration |
| `tests/` (all 6 test files, 36 tests) | **Member 4** | All Members | Automated regression and unit test suite |
| `reports/`, `TEAM_RESPONSIBILITIES.md` | **Member 4** | All Members | System documentation, architectural reports, deployment |

---

## 6. Inter-Component Dependencies & Interface Contracts

```mermaid
classDiagram
    class SpeechPipeline {
        +transcribe(audio_bytes) str
    }
    class LinguisticEngine {
        +clean_text(raw_text) str
        +rule_based_isl_gloss(text) List~str~
    }
    class NeuralSeq2Seq {
        +predict(text) List~str~
        +forward(src, tgt) Tensor
    }
    class AvatarRenderer {
        +setGlosses(List~str~) void
        +playGesture(gesture_name) void
        +fitCameraToCharacter() void
    }
    class OrchestratorPipeline {
        +process_audio(audio) Dict
        +process_text(text) Dict
    }

    SpeechPipeline --> OrchestratorPipeline : English Text
    LinguisticEngine --> OrchestratorPipeline : Normalized Tokens / Fallback
    NeuralSeq2Seq --> OrchestratorPipeline : Predicted Glosses
    OrchestratorPipeline --> AvatarRenderer : Validated Gloss Sequence
```

### 6.1 Data Contract Specifications
1. **Linguistic Contract (Member 1 $\leftrightarrow$ Member 2 & 4):**
   ```python
   def rule_based_isl_gloss(text: str) -> List[str]:
       """
       Input:  "Where can I find the library?"
       Output: ["LIBRARY", "WHERE"]
       Contract Guarantees:
       - No lowercase tokens
       - No English stopwords ('can', 'i', 'the')
       - All returned tokens exist in uppercase standard orthography
       """
   ```

2. **Neural Prediction Contract (Member 2 $\leftrightarrow$ Member 4):**
   ```python
   class MultiTaskISLSystem:
       def predict(self, text: str) -> List[str]:
           """
           Input:  Cleaned English string
           Output: Deduplicated gloss list, e.g., ['DOCTOR', 'HELP', 'PLEASE']
           Guarantees:
           - Consecutive duplicates suppressed
           - Low-confidence or invalid sequences trigger rule-engine fallback
           """
   ```

3. **Kinematic Animation Contract (Member 3 $\leftrightarrow$ Member 4):**
   ```json
   {
     "sign_sequence": ["HELLO", "THANK_YOU"],
     "timeline": [
       {"gloss": "HELLO", "duration": 1.2, "status": "animated"},
       {"gloss": "THANK_YOU", "duration": 1.4, "status": "animated"}
     ],
     "interpolation": "smoothstep"
   }
   ```

---

## 7. Responsibility Matrix (RACI)

**R** = Responsible (Does the work)  
**A** = Accountable (Final approval & technical ownership)  
**C** = Consulted (Provides two-way feedback/inputs)  
**I** = Informed (Notified of progress and decisions)

| Functional Area / Technical Task | Member 1 (Data & Rules) | Member 2 (Deep Learning) | Member 3 (3D Avatar) | Member 4 (Integration & QA) |
| :--- | :---: | :---: | :---: | :---: |
| Dataset Extraction & Cleaning (31k pairs) | **R / A** | C | I | I |
| Linguistic Normalization & Contraction Rules | **R / A** | C | I | C |
| SVO to SOV Rule-Based Translation Engine | **R / A** | C | C | I |
| BiLSTM with Attention Model Implementation | C | **R / A** | I | C |
| Transformer Seq2Seq Model Implementation | I | **R / A** | I | C |
| Neural Model Training & Checkpointing | C | **R / A** | I | I |
| Repetition Penalties & Decoding Strategies | C | **R / A** | I | C |
| 3D Rigged Avatar Integration (.glb) | I | I | **R / A** | C |
| Three.js WebGL Rendering & Lighting Pipeline | I | I | **R / A** | C |
| Skeletal Kinematics & Elbow Inversion Fixes | C | I | **R / A** | I |
| ISL Gesture Registry (`gestures_map.json`) | C | I | **R / A** | C |
| Whisper STT Audio Pipeline Integration | C | I | I | **R / A** |
| Streamlit Full-Stack Application Layout | I | C | C | **R / A** |
| Automated Pytest Suite (36 Tests) | C | C | C | **R / A** |
| End-to-End Latency Benchmarking | I | C | C | **R / A** |

---

## 8. Feature Completion Status Supported by Repository Evidence

| Subsystem / Feature | Responsible | Status | Empirical Repository Evidence |
| :--- | :---: | :---: | :--- |
| **ISLTranslate Dataset Preparation** | Member 1 | **Completed** | `data/isltranslate_processed/` contains 31,215 sanitized sentence pairs partitioned into reproducible splits. |
| **Linguistic Rule Engine** | Member 1 | **Completed** | `src/data/isl_grammar.py` verified with 116+ lexical entries, WH-word inversion, negation appending, and copula deletion. Re-exported in `src/translation/rule_engine.py`. |
| **BiLSTM + Attention Seq2Seq** | Member 2 | **Completed** | `checkpoints/isltranslate_bilstm_best.pt` exists and validates with **Val Loss: 0.9534, Macro F1: 85.05%**. Verified in `tests/test_phase4_translation.py`. |
| **Transformer Seq2Seq Model** | Member 2 | **Completed** | `checkpoints/isltranslate_transformer_best.pt` exists (**Val Loss: 5.1327, Macro F1: 43.19%**), documenting comparative performance trade-offs. |
| **Three.js WebGL Avatar Engine** | Member 3 | **Completed** | `avatar/threejs_viewer.html` features real-time 70-bone rig control, `fitCameraToCharacter()`, studio lighting, and smoothstep interpolation. |
| **Frustum Culling & Rig Bug Fix** | Member 3 | **Completed** | `child.frustumCulled = false` override in `threejs_viewer.html` eliminates 0.01-scale armature clipping. |
| **Elbow Inversion Kinematics** | Member 3 | **Completed** | Corrected Euler Y signs ($+y$ right forearm, $-y$ left forearm) implemented in `avatar/gestures_map.json`. Verified in `tests/test_phase7_ui_avatar.py`. |
| **Streamlit Interactive UI** | Member 4 | **Completed** | `app/app.py` running live with responsive 680px avatar stage, audio recorder, timeline, and model metrics viewer. |
| **End-to-End Inference Pipeline** | Member 4 | **Completed** | `src/inference/pipeline.py` integrates Whisper ASR $\to$ Normalizer $\to$ BiLSTM $\to$ Rule Fallback $\to$ Timeline. |
| **Automated Test Suite** | Member 4 | **Completed** | `pytest -q` reports **36 passed in 7.28s** across 6 test modules covering speech, avatar, translation, integrity, generalization, and UI. |
| **Continuous Sign Transitions** | Member 3 | **Partial** | Single-sign and sequential sign keyframes are functional; co-articulation blending between consecutive compound signs is under active development. |
| **Facial Non-Manual Markers** | Member 3 | **Planned** | Facial blendshapes for interrogative eyebrow furrowing are cataloged in the roadmap. |

---

## 9. Acceptance Criteria and Verification Requirements

To ensure software engineering rigor, each member's contributions are bounded by verifiable acceptance criteria:

### Member 1:
- [x] All 31,215 sentence pairs must parse without encoding errors, NaN values, or missing fields.
- [x] Rule engine must correctly place WH-words at the sentence terminus across 100% of test questions.
- [x] Zero English copulas (`is`, `am`, `are`, `were`) may leak into generated rule-based glosses.
- [x] Must execute deterministically without external network requests.

### Member 2:
- [x] PyTorch model forward pass must support variable-length batch sequences padded with `<pad>`.
- [x] BiLSTM checkpoint must achieve $>80\%$ Macro F1 on the ISLTranslate test split.
- [x] Model decoding must execute in $<100\text{ ms}$ on standard CPU hardware.
- [x] Repetition penalty must prevent infinite token loops during greedy decoding.

### Member 3:
- [x] Avatar must render immediately in WebGL without camera clipping or blank screens.
- [x] Arm movements must adhere to physical anatomical limits (no backward elbow bending).
- [x] Hand, wrist, and finger bones must respond to keyframe transitions within 60 FPS rendering budget.
- [x] Unmapped glosses must gracefully display a fallback indicator rather than crash WebGL context.

### Member 4:
- [x] Full test suite (`pytest -q`) must pass with 0 failures or errors.
- [x] Streamlit UI must load within 3 seconds and handle both audio and text inputs.
- [x] Pipeline orchestration must catch audio format exceptions and provide user-friendly feedback.
- [x] Latency budget from audio input to animation trigger must not exceed 1.0 second on local hardware.

---

## 10. Suggested Milestones for Completing Remaining Work

```mermaid
timeline
    title Project Completion Roadmap
    Milestone 1 : Vocabulary Expansion to 200+ Signs : Continuous Sign Co-Articulation Blending
    Milestone 2 : Facial Non-Manual Marker Blendshapes : Transformer Pretraining & Regularization
    Milestone 3 : Real-Time WebRTC Audio Streaming : User Evaluation Study with DHH Stakeholders
```

1. **Milestone 1: Lexical Expansion & Co-Articulation Blending (Target: Week 2)**
   - Expand `avatar/gestures_map.json` from core vocabulary to 150+ common domain signs (hospital, banking, education).
   - Implement spherical linear interpolation (Slerp) on quaternions for continuous transitions between consecutive signs to eliminate neutral rest-pose resets.
2. **Milestone 2: Non-Manual Markers (NMM) & Transformer Fine-Tuning (Target: Week 4)**
   - Add morph targets (blendshapes) for facial expressions (eyebrow raise for yes/no questions, eyebrow furrow for WH-questions).
   - Apply BPE tokenization and back-translation data augmentation to improve Transformer generalization on low-resource parallel data.
3. **Milestone 3: Streaming WebRTC & Human Evaluation Study (Target: Week 6)**
   - Replace chunked audio recording with continuous WebRTC audio streaming for near-zero latency.
   - Conduct structured qualitative usability evaluation with native ISL signers to score grammatical naturalness and visual comprehensibility.

---

## 11. Individual Presentation and Faculty Viva Talking Points

Each team member should master the following technical talking points and anticipated viva defense questions:

---

### Member 1 — Presentation & Viva Guide
#### Presentation Talking Points:
- *"I established the computational linguistics and data engineering foundation for the project, analyzing and preprocessing 31,215 English–ISL parallel sentence pairs."*
- *"Because ISL grammar does not follow English SVO syntax, I designed a deterministic linguistic rule engine that executes auxiliary verb elimination, pronoun normalization, WH-word terminal movement, and negation relocation."*
- *"I developed leak-proof train/validation/test splitting protocols to ensure our neural translation models could not memorize overlapping sentence frames."*
- *"My rule engine serves as both our strong non-neural baseline and the fail-safe fallback mechanism when neural translation encounters low confidence or out-of-vocabulary terms."*

#### Viva Defense Q&A:
> **Faculty Question:** *Why can't you just translate English to ISL by replacing words one-by-one?*  
> **Member 1 Answer:** "Word-by-word substitution completely violates ISL syntax. English is an SVO language with inflectional morphology and copula verbs ('is', 'was'). ISL is an SOV, topic-comment visual-spatial language that does not sign copulas or articles. For example, *'Where is the library?'* signed verbatim produces incorrect signs for *'where'* and *'is'*. In ISL, the topic comes first and the interrogative particle comes last: `['LIBRARY', 'WHERE']`. My rule engine enforces these structural transformations."

> **Faculty Question:** *How did you handle the lack of one-to-one word correspondence in your dataset?*  
> **Member 1 Answer:** "I built multi-word phrase matching into our linguistic tokenizer. Concepts that require multiple words in spoken English—such as *'railway station'* or *'bus stand'*—represent single lexical signs in ISL (`RAILWAY_STATION`, `BUS_STAND`). My tokenizer checks 2-gram and 3-gram windows before unigrams to map compounds into single gloss tokens."

---

### Member 2 — Presentation & Viva Guide
#### Presentation Talking Points:
- *"I architected, trained, and evaluated our neural translation models, focusing on sequence-to-sequence translation with attention mechanisms."*
- *"I implemented a Bidirectional LSTM encoder with Bahdanau additive attention, achieving 85.05% Macro F1 and 0.9534 validation loss on the ISLTranslate dataset."*
- *"I also implemented and benchmarked a multi-head Transformer Seq2Seq model, providing an empirical comparative study on why BiLSTM outperforms Transformer in low-resource parallel corpora."*
- *"To address common sequence generation pathologies, I implemented repetition penalties and temperature-controlled decoding to suppress repetitive loops."*

#### Viva Defense Q&A:
> **Faculty Question:** *Why did your BiLSTM model outperform the Transformer model (85% F1 vs 43% F1)?*  
> **Member 2 Answer:** "Transformers rely on multi-head self-attention without recurrence, which gives them high expressiveness but zero inductive bias regarding sequence order. Consequently, Transformers are notoriously data-hungry and prone to severe overfitting on small parallel datasets (31,000 sentences). BiLSTMs possess an innate sequential inductive bias through recurrent state transitions, allowing them to generalize effectively on moderate-sized corpora without requiring millions of pretraining pairs."

> **Faculty Question:** *Explain how Bahdanau attention works in your model mathematically.*  
> **Member 2 Answer:** "Bahdanau attention computes dynamic alignment scores between the current decoder hidden state $s_i$ and each encoder hidden state $h_j$ using a feed-forward layer:
> $$\text{score}(s_i, h_j) = v_a^\top \tanh(W_a s_i + U_a h_j)$$
> Applying softmax yields attention weights $\alpha_{ij}$, which produce a context vector $c_i = \sum \alpha_{ij} h_j$. This allows the decoder to focus selectively on specific English source words regardless of distance in the sequence."

---

### Member 3 — Presentation & Viva Guide
#### Presentation Talking Points:
- *"I developed the 3D visual-spatial rendering and sign kinematics pipeline using a 70-bone humanoid avatar rendered via Three.js in WebGL."*
- *"I authored our gesture registry in `avatar/gestures_map.json`, translating anatomical ISL parameters—handshape, palm orientation, location, and movement—into bone Euler angle trajectories."*
- *"I diagnosed and resolved critical graphics bugs, including Three.js frustum culling failures on 0.01-scale armatures and inverted elbow Euler rotations that previously caused unnatural arm poses."*
- *"I implemented real-time smoothstep Hermite interpolation to generate smooth, natural transitions between sign keyframes at a consistent 60 frames per second."*

#### Viva Defense Q&A:
> **Faculty Question:** *Why did the avatar previously appear invisible or break when rendering arms?*  
> **Member 3 Answer:** "The 3D model asset has a root `Armature` node scaled down by 0.01. Three.js calculates bounding boxes for view frustum culling based on unscaled node coordinates; as a result, the camera culling algorithm determined the model was outside the viewing volume and culled the geometry. I fixed this by traversing the scene graph and enforcing `child.frustumCulled = false`. Additionally, I corrected elbow rotation conventions: arm flexion is asymmetric in skeletal rigs—the right forearm requires positive Y rotation while the left requires negative Y rotation."

> **Faculty Question:** *How do you validate that an avatar animation is linguistically accurate, not just visually smooth?*  
> **Member 3 Answer:** "We strictly separate kinematic smoothness from linguistic validity. Smoothness is evaluated computationally via Hermite interpolation curve continuity and frame rate. Linguistic validity is verified by evaluating the 4 classical phonological parameters of sign language: Handshape, Orientation, Location, and Movement against standard ISL dictionary references (such as ISLRTC). An animation can be perfectly smooth but communicate an incorrect sign if palm orientation or hand position is misaligned."

---

### Member 4 — Presentation & Viva Guide
#### Presentation Talking Points:
- *"I served as full-stack systems architect and quality assurance engineer, integrating speech recognition, linguistic preprocessing, neural translation, and 3D rendering into a unified application."*
- *"I built our interactive Streamlit application featuring a dedicated 680px 3D avatar viewport, multi-modal audio/text input, live playback timeline, and real-time model benchmarking dashboards."*
- *"I authored and maintained our automated regression suite of 36 unit, integration, and generalization tests across 6 modules, with 100% test pass rate in under 8 seconds."*
- *"I benchmarked pipeline latency and engineered resilient error handling, ensuring graceful degradation if audio capture fails or unmapped signs are encountered."*

#### Viva Defense Q&A:
> **Faculty Question:** *What was your testing strategy to guarantee that components from Members 1, 2, and 3 did not break each other?*  
> **Member 4 Answer:** "I established strict interface contracts validated by 36 automated pytest cases across 6 test phases. For example, `test_phase4_translation.py` validates that Member 2's neural models output valid token lists that match Member 3's gesture registry in `test_phase2_avatar.py`. Any breaking change in vocabulary, return types, or bone mappings immediately fails the test suite before touching the UI."

> **Faculty Question:** *What is the end-to-end latency of the system and where is the bottleneck?*  
> **Member 4 Answer:** "Total end-to-end latency is approximately 470–500 ms on a standard machine. The primary bottleneck is speech-to-text acoustic processing via Whisper base, which accounts for $\approx 420\text{ ms}$ (85% of execution time). In contrast, Member 2's BiLSTM translation executes in $\approx 38\text{ ms}$, and Member 3's WebGL animation trigger takes $\approx 15\text{ ms}$. This confirms that our custom deep learning and rendering subsystems operate with real-time efficiency."

---

## 12. Known Technical Limitations & Project Risks

| Risk / Limitation | Impact Level | Technical Cause | Mitigation / Roadmap Strategy |
| :--- | :---: | :--- | :--- |
| **Out-of-Vocabulary (OOV) English Terms** | Medium | Specialized or uncommon English proper nouns not present in training corpus. | Member 1's rule-based engine includes fallback gloss passing; fingerspelling letter-by-letter avatar fallback planned. |
| **Co-articulation Jerkiness Between Signs** | Medium | Avatar currently returns to neutral rest pose between distinct signs in compound phrases. | Implementing quaternion Slerp blending directly between consecutive gesture poses without neutral resets. |
| **Lack of Facial Non-Manual Markers (NMM)** | High | ISL grammar conveys questions and intensity through facial expressions (raised/furrowed brows, mouth morphemes). | Blendshape morph targets cataloged for Milestone 2 implementation on humanoid avatar face mesh. |
| **Transformer Generalization on Small Data** | Low | Transformer Seq2Seq overfits when trained from scratch on 31,000 sentences. | Retained high-performing BiLSTM + Attention as default production model; Transformer retained for research benchmarking. |
| **Acoustic Background Noise in Whisper ASR** | Low | Audio capture in loud environments can induce transcription hallucinations. | Preprocessing pipeline incorporates RMS energy noise-gate checks and clear fallback error alerts in Streamlit. |

---

## 13. Verification and Audit Sign-Off

- **Pytest Suite Status:** 36 Passed / 0 Failed / 0 Warnings (Execution Time: 7.28s)
- **Production Server:** Streamlit Daemon Running on `http://localhost:8501`
- **Trained Model Checkpoints:** Verified in `checkpoints/isltranslate_bilstm_best.pt` & `checkpoints/isltranslate_transformer_best.pt`
- **3D Asset Integrity:** Verified in `avatar/threejs_viewer.html` and `avatar/models/humanoid_avatar.glb`

*Document finalized and approved for university faculty review.*
