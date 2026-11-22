//! End-to-end feature audit against a real GGUF model (CPU only).
//!
//! Run with: nve feature-check --model <file.gguf>
//! Every check is self-contained and reports PASS/FAIL independently.

use anyhow::{anyhow, Result};
use novium_virt_core::edge::EdgeProfile;
use novium_virt_llm::engine::speculative::SpeculativeConfig;
use novium_virt_llm::sampling::guided::GuidedMode;
use novium_virt_llm::sampling::SamplingParams;
use novium_virt_llm::InferenceEngine;

use crate::load_engine;

type CheckFn = Box<dyn Fn() -> Result<String> + 'static>;

/// Token id with the highest logit, or 0 for an empty logit vector.
fn argmax_id(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum();
    let na: f64 = a
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    let nb: f64 = b
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    dot / (na * nb).max(1e-30)
}

fn greedy_logits(engine: &mut InferenceEngine, prompt: &str) -> Result<(Vec<f32>, u32)> {
    let ids = engine.tokenizer.encode(prompt);
    let hidden = engine.prefill(&ids)?;
    let logits = engine.logits(&hidden);
    let top = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .ok_or_else(|| anyhow!("empty logits"))?;
    Ok((logits, top))
}

pub fn run(model: &str, prompt: &str, filter: &str) -> Result<()> {
    let mut checks: Vec<(&str, CheckFn)> = Vec::new();
    let model = model.to_string();
    let prompt = prompt.to_string();

    macro_rules! add {
        ($name:expr, $body:expr) => {
            checks.push(($name, Box::new($body)));
        };
    }

    // ---- core correctness -------------------------------------------------
    add!("baseline_greedy", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            let mut e = load_engine(&model, false, 2048, None)?;
            let (logits, top) = greedy_logits(&mut e, &prompt)?;
            assert_eq!(top, 12095, "expected ' Paris' argmax, got {top}");
            Ok(format!("argmax={top}, logits={}", logits.len()))
        }
    });

    add!("deterministic_sampling", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            let mut a = load_engine(&model, false, 2048, None)?;
            let mut b = load_engine(&model, false, 2048, None)?;
            a.params = SamplingParams::deterministic(1234);
            b.params = SamplingParams::deterministic(1234);
            let ta = a.generate(&prompt, 16)?;
            let tb = b.generate(&prompt, 16)?;
            assert_eq!(ta, tb, "same seed produced different text");
            Ok(format!("reproducible: {:?}", &ta[..ta.len().min(48)]))
        }
    });

    add!("bad_words_and_force_tokens", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            use novium_virt_llm::sampling::sample;
            let mut e = load_engine(&model, false, 2048, None)?;
            let ids = e.tokenizer.encode(&prompt);
            let hidden = e.prefill(&ids)?;
            let logits = e.logits(&hidden);

            let mut params = SamplingParams::default();
            params.temperature = 0.0;
            params.bad_words = vec![12095];
            let t_bad = sample(&logits, &params, &mut e.rng, &ids);
            assert_ne!(t_bad, 12095, "bad_words token was still sampled");

            params.force_tokens = vec![12095];
            let t_force = sample(&logits, &params, &mut e.rng, &ids);
            assert_eq!(t_force, 12095, "force_tokens token was not sampled");
            Ok(format!("bad_words -> {t_bad}, force_tokens -> {t_force}"))
        }
    });

    add!("stochastic_top_k_top_p", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            use novium_virt_llm::sampling::sample;
            let mut e = load_engine(&model, false, 2048, None)?;
            let ids = e.tokenizer.encode(&prompt);
            let hidden = e.prefill(&ids)?;
            let logits = e.logits(&hidden);
            let params = SamplingParams {
                temperature: 0.9,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.01,
                seed: 99,
                ..SamplingParams::default()
            };
            let vocab = logits.len();
            let mut history = ids.clone();
            let mut out = Vec::new();
            for _ in 0..8 {
                let t = sample(&logits, &params, &mut e.rng, &history) as u32;
                assert!((t as usize) < vocab);
                out.push(t);
                history.push(t);
            }
            Ok(format!("sampled {:?}", &out[..4]))
        }
    });

    add!("beam_search", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            let mut e = load_engine(&model, false, 2048, None)?;
            let beams = e.generate_beam(&prompt, 8, 2)?;
            assert_eq!(beams.len(), 2, "expected 2 beams");
            assert!(beams.iter().all(|b| !b.is_empty()), "empty beam");
            Ok(format!("beams={}, len0={}", beams.len(), beams[0].len()))
        }
    });

    add!("guided_json", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            let mut e = load_engine(&model, false, 2048, None)?;
            e.params.temperature = 0.0;
            let schema = r#"{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]}"#;
            e.set_guided(Some(&GuidedMode::Json(schema.to_string())))?;
            assert!(e.guided.is_some(), "guided state not installed");
            let out = e.generate(&prompt, 16)?;
            assert!(
                out.trim_start().starts_with('{'),
                "guided JSON must start with '{{', got {out:?}"
            );
            e.set_guided(None)?;
            assert!(e.guided.is_none(), "guided state not cleared");
            Ok(format!(
                "guided JSON starts with '{{', out={:?}",
                &out[..out.len().min(48)]
            ))
        }
    });

    add!("guided_regex", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            let mut e = load_engine(&model, false, 2048, None)?;
            e.params.temperature = 0.0;
            e.set_guided(Some(&GuidedMode::Regex(r"[0-9]{3}-[0-9]{2}".to_string())))?;
            let out = e.generate(&prompt, 12)?;
            assert!(
                out.chars().all(|c| c.is_ascii_digit() || c == '-') && out.contains('-'),
                "guided regex output must match [0-9]+-[0-9]+, got {out:?}"
            );
            e.set_guided(None)?;
            Ok(format!(
                "guided regex conforms, out={:?}",
                &out[..out.len().min(60)]
            ))
        }
    });

    add!("lora_adapter", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            use novium_virt_llm::engine::lora::LoraAdapter;
            use std::collections::HashMap;
            let mut e = load_engine(&model, false, 2048, None)?;
            let target = "blk.0.attn_q.weight";
            let mut a = HashMap::new();
            let mut b = HashMap::new();
            a.insert(target.to_string(), vec![0.01f32; 1024]);
            b.insert(target.to_string(), vec![0.01f32; 2048]);
            let adapter = LoraAdapter {
                name: "audit".into(),
                rank: 1,
                alpha: 1.0,
                target: vec![target.to_string()],
                a,
                b,
            };
            e.lora.add(adapter).map_err(|s| anyhow!(s))?;
            e.set_lora_adapter(Some("audit"))?;
            let (baseline, _) = {
                let mut plain = load_engine(&model, false, 2048, None)?;
                greedy_logits(&mut plain, &prompt)?
            };
            let delta = e
                .lora
                .active_delta(target, 1024, 2048)
                .ok_or_else(|| anyhow!("no LoRA delta for target"))?;
            assert_eq!(delta.len(), 1024 * 2048);
            let (adapted, _) = greedy_logits(&mut e, &prompt)?;
            assert!(
                adapted.iter().all(|v| v.is_finite()),
                "non-finite LoRA logits"
            );
            e.set_lora_adapter(None)?;
            Ok(format!(
                "lora active, finite logits, cos={:.6}",
                cos(&baseline, &adapted)
            ))
        }
    });

    // ---- execution-mode equivalence --------------------------------------
    let equivalence = [
        ("fusion", vec!["--fusion"]),
        ("fused_qkv", vec!["--fused-qkv"]),
        ("kv_quant", vec!["--kv-quant"]),
        ("tensor_parallel2", vec!["--tensor-parallel", "2"]),
        ("edge_profile", vec!["--edge"]),
    ];
    for (name, flags) in equivalence {
        add!(name, {
            let model = model.clone();
            let prompt = prompt.clone();
            let flags = flags.clone();
            move || {
                let mut base = load_engine(&model, false, 2048, None)?;
                let (bl, bt) = greedy_logits(&mut base, &prompt)?;
                let mut alt = load_engine(&model, false, 2048, None)?;
                if flags.iter().any(|f| *f == "--fusion") {
                    alt.set_fusion_enabled(true);
                }
                if flags.iter().any(|f| *f == "--fused-qkv") {
                    alt.set_fused_qkv(true);
                }
                if flags.iter().any(|f| *f == "--kv-quant") {
                    alt.set_kv_quantized(true)?;
                }
                if flags.iter().any(|f| *f == "--tensor-parallel") {
                    alt.tensor_parallel = 2;
                }
                if flags.iter().any(|f| *f == "--edge") {
                    let p = EdgeProfile::default();
                    alt.tensor_parallel = p.tensor_parallel;
                    alt.set_kv_quantized(p.quantize_kv)?;
                }
                let (al, at) = greedy_logits(&mut alt, &prompt)?;
                assert_eq!(bt, at, "argmax changed: {bt} -> {at}");
                let c = cos(&bl, &al);
                assert!(c > 0.99, "{name} logits diverged: cos={c}");
                Ok(format!("cos={c:.6}, argmax={at}"))
            }
        });
    }

    add!("tiered_loading", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            let mut base = load_engine(&model, false, 2048, None)?;
            let (bl, bt) = greedy_logits(&mut base, &prompt)?;
            let mut tiered = load_engine(&model, true, 2048, None)?;
            let (tl, tt) = greedy_logits(&mut tiered, &prompt)?;
            assert_eq!(bt, tt);
            let c = cos(&bl, &tl);
            assert!(c > 0.99, "tiered logits diverged: cos={c}");
            Ok(format!("cos={c:.6}, argmax={tt}"))
        }
    });

    add!("prefill_chunk_equivalence", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            let mut a = load_engine(&model, false, 2048, None)?;
            let ids = a.tokenizer.encode(&prompt);
            let ha = a.prefill(&ids)?;
            let la = a.logits(&ha);
            let mut b = load_engine(&model, false, 2048, None)?;
            let hb = b.prefill_chunk(&ids, 0, b.req_id)?;
            let lb = b.logits(&hb);
            let c = cos(&la, &lb);
            assert!(c > 0.999, "prefill_chunk diverged: cos={c}");
            Ok(format!("cos={c:.6}"))
        }
    });

    // ---- batching / KV cache ----------------------------------------------
    add!("continuous_batching", {
        let model = model.clone();
        move || {
            use novium_virt_llm::engine::batch::Priority;
            use novium_virt_llm::engine::batch::RequestOptions;
            let e = load_engine(&model, false, 2048, None)?;
            let ids = e.tokenizer.encode("The capital of France is");
            let batch = novium_virt_llm::BatchEngine::new(
                e,
                novium_virt_llm::BatchConfig {
                    max_batch: 4,
                    chunk_size: 8,
                    ..novium_virt_llm::BatchConfig::default()
                },
            );
            let (id1, mut rx1) = batch.submit_with_options(
                ids.clone(),
                SamplingParams::deterministic(1),
                RequestOptions {
                    priority: Priority::High,
                    max_tokens: 8,
                    ..RequestOptions::default()
                },
            );
            let (_id2, mut rx2) = batch.submit(ids, SamplingParams::deterministic(2), 8);
            let mut finished = 0;
            let mut text = String::new();
            for _ in 0..300 {
                batch.tick()?;
                while let Ok(ev) = rx1.try_recv() {
                    text.push_str(&ev.text);
                    if ev.finish {
                        finished += 1;
                    }
                }
                while let Ok(ev) = rx2.try_recv() {
                    if ev.finish {
                        finished += 1;
                    }
                }
                if finished == 2 {
                    break;
                }
            }
            assert_eq!(finished, 2, "both batched requests must finish");
            assert!(text.contains("Paris"), "batch output unexpected: {text:?}");
            let _ = id1;
            Ok(format!(
                "2 requests finished, text={:?}",
                &text[..text.len().min(40)]
            ))
        }
    });

    add!("prefix_cache", {
        let model = model.clone();
        move || {
            use novium_virt_kvcache::PagedKvStore;
            let mut e = load_engine(&model, false, 2048, None)?;
            let ids = e.tokenizer.encode("The capital of France is");
            let _ = e.prefill(&ids)?;
            let hash = PagedKvStore::hash_tokens(&ids);
            let layer = 0usize;
            let blocks = e
                .kv_store
                .tables
                .get(&(e.req_id, layer))
                .map(|t| t.blocks.clone())
                .unwrap_or_default();
            assert!(!blocks.is_empty(), "no KV blocks after prefill");
            e.kv_store.cache_prefix(hash, layer, blocks.clone())?;
            let got = e
                .kv_store
                .lookup_prefix(hash, layer)
                .ok_or_else(|| anyhow!("prefix miss"))?;
            assert_eq!(got, blocks);
            let req2 = e.req_id + 1000;
            e.kv_store.adopt_prefix(req2, layer, got)?;
            assert!(e.kv_store.kv_len(req2, layer) > 0);
            e.kv_store.free_request(req2)?;
            Ok(format!(
                "prefix blocks={}, kv_len={}",
                blocks.len(),
                e.kv_store.kv_len(e.req_id, layer)
            ))
        }
    });

    add!("decode_batch_equivalence", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            use novium_virt_llm::engine::DecodeItem;
            let mut seq = load_engine(&model, false, 2048, None)?;
            seq.params.temperature = 0.0;
            let ids = seq.tokenizer.encode(&prompt);
            let h = seq.prefill(&ids)?;
            let l = seq.logits(&h);
            let t0 = argmax_id(&l);
            let h1 = seq.forward_transformer(t0, ids.len(), seq.req_id)?;
            let l1 = seq.logits(&h1);
            let t1 = argmax_id(&l1);

            let mut bat = load_engine(&model, false, 2048, None)?;
            bat.params.temperature = 0.0;
            let _ = bat.prefill(&ids)?;
            let mut items = vec![DecodeItem {
                req_id: bat.req_id,
                token: t0,
                pos: ids.len(),
                history: ids.clone(),
                params: bat.params.clone(),
                guided: None,
                hidden_out: None,
                hidden_index: 0,
            }];
            let out = bat.decode_batch(&mut items)?;
            assert_eq!(
                out[0], t1,
                "decode_batch prediction {0} != sequential {t1}",
                out[0]
            );
            Ok(format!("t0={t0}, t1={t1}"))
        }
    });

    add!("speculative_equivalence", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            use novium_virt_llm::engine::speculative::speculative_decode_with_stats;
            let mut target = load_engine(&model, false, 2048, None)?;
            let mut draft = load_engine(&model, false, 2048, None)?;
            let ids = target.tokenizer.encode(&prompt);
            let cfg = SpeculativeConfig {
                gamma: 4,
                max_tokens: 16,
                temperature: 0.0,
                ..SpeculativeConfig::default()
            };
            let (spec, stats) = speculative_decode_with_stats(&mut target, &mut draft, &ids, &cfg)?;
            let mut plain = load_engine(&model, false, 2048, None)?;
            plain.params.temperature = 0.0;
            let greedy = plain.generate(&prompt, 16)?;
            let spec_text = target.tokenizer.decode(&spec);
            let n = 60.min(spec_text.len()).min(greedy.len());
            assert_eq!(
                &spec_text[..n],
                &greedy[..n],
                "speculative prefix differs from greedy"
            );
            Ok(format!(
                "rounds={}, accepted={}/{}, tokens={}",
                stats.rounds,
                stats.accepted,
                stats.proposed,
                spec.len()
            ))
        }
    });

    // ---- NVE-only / added features ----------------------------------------
    add!("sliding_window_math", {
        let model = model.clone();
        move || {
            use novium_virt_llm::engine::sliding::{
                bounded_kv_bytes, need_replay, replay_tokens, visible_range, SlidingWindow,
            };
            let cfg = SlidingWindow {
                window: 8,
                replay: 2,
            };
            assert_eq!(visible_range(7, &cfg), 0..8);
            assert_eq!(visible_range(8, &cfg), 1..9);
            assert!(!need_replay(7, &cfg));
            assert!(need_replay(8, &cfg));
            let all: Vec<u32> = (0..20).collect();
            assert_eq!(replay_tokens(&all, 19, &cfg), vec![14, 15, 16, 17, 18, 19]);
            let e = load_engine(&model, false, 2048, None)?;
            let m = e.model.config();
            let bytes = bounded_kv_bytes(
                m.num_layers,
                m.num_kv_heads * m.head_dim,
                &SlidingWindow::default(),
                4,
            );
            assert!(bytes > 0);
            Ok(format!("bounded_kv_bytes={bytes}"))
        }
    });

    add!("out_of_order_scheduler", {
        move || {
            use novium_virt_llm::engine::out_of_order::{OooScheduler, StepKind, StepResult};
            let mut s = OooScheduler::new(8);
            let ids: Vec<u64> = (0..4)
                .map(|seq| s.submit(7, seq, StepKind::Decode, 1.0, vec![]))
                .collect();
            let dispatched = s.dispatch();
            assert_eq!(dispatched.len(), 4);
            for (pos, token) in [(2usize, 20u32), (0, 0), (3, 30), (1, 10)] {
                s.complete(StepResult {
                    id: ids[pos],
                    ok: true,
                    output_tokens: vec![token],
                    ms: 1.0,
                })?;
            }
            let results = s.ready_results(7);
            assert_eq!(results.len(), 4);
            assert_eq!(
                results
                    .iter()
                    .map(|r| r.output_tokens[0])
                    .collect::<Vec<_>>(),
                vec![0, 10, 20, 30]
            );
            Ok(format!("ooo stats={:?}", s.stats()))
        }
    });

    add!("device_fusion", {
        let model = model.clone();
        move || {
            use novium_virt_core::{Arch, DeviceMesh, DeviceSpec};
            let mut e = load_engine(&model, false, 2048, None)?;
            e.mesh = DeviceMesh::new(vec![DeviceSpec {
                id: "x86-cpu0".into(),
                arch: Arch::X86_64,
                tflops: 16.0,
                vram_mb: 32768,
                mem_bw_mbps: 200_000.0,
                latency_us: 2.0,
                numa_node: 0,
                pcie_addr: None,
                network_group: 0,
                load_factor: 0.0,
                supports_same_network_comm: true,
            }]);
            e.enable_device_fusion(novium_device_fusion::FusionPolicy::Balanced)?;
            assert!(e.device_fusion.is_some(), "no fusion session");
            let plan = e.fusion_plan();
            Ok(format!("fusion plan: {}", plan.describe()))
        }
    });

    add!("context_fabric", {
        move || {
            use novium_context_fabric::ContextFabric;
            let mut fabric = ContextFabric::new(65536, 64).with_blocks_per_layer(8);
            let root = fabric.create("prefix", 4, 0x1234)?;
            let forked = fabric.fork("prefix", "branch")?;
            let prefix_id = fabric
                .get("prefix")
                .ok_or_else(|| anyhow!("missing prefix"))?
                .id;
            let branch_id = fabric
                .get("branch")
                .ok_or_else(|| anyhow!("missing branch"))?
                .id;
            assert_eq!(prefix_id, root);
            assert_eq!(branch_id, forked);
            assert_ne!(forked, root, "fork must be a distinct context id");
            let stats = fabric.stats();
            assert!(stats.contexts >= 2);
            fabric.release("branch")?;
            assert!(fabric.get("branch").is_none());
            Ok(format!(
                "contexts={}, shared={}, fork=CoW",
                stats.contexts, stats.shared_blocks
            ))
        }
    });

    add!("replay_manifest", {
        move || {
            use novium_virt_runtime::replay::{
                hash_tokens, ReplayKind, ReplayManifest, ReplayRecorder, ReplayVerifier,
            };
            let mut rec = ReplayRecorder::new("audit", 0xDEAD_BEEF);
            rec.record(ReplayKind::Token {
                id: 12095,
                logprob_micros: -1_250_000,
            });
            rec.record(ReplayKind::Request {
                prompt_hash: hash_tokens(&[785, 6722]),
                params_hash: 7,
            });
            let manifest = rec.finish();
            let json = manifest.to_json()?;
            let restored = ReplayManifest::from_json(&json)?;
            let report = ReplayVerifier::new(manifest).verify(&restored)?;
            assert!(report.ok, "replay verify failed: {report:?}");
            Ok(format!(
                "events={}, hash={:x}",
                report.events_checked, restored.final_hash
            ))
        }
    });

    add!("expert_parallel_config", {
        let model = model.clone();
        move || {
            use novium_virt_llm::engine::expert_parallel::ExpertParallelConfig;
            let cfg = ExpertParallelConfig::new(2, 0, 4, 2);
            cfg.validate()?;
            let mut e = load_engine(&model, false, 2048, None)?;
            e.enable_expert_parallel(2, 0)?;
            assert!(e.expert_parallel.is_some());
            Ok(format!(
                "experts/rank={}, top_k={}",
                cfg.experts_per_rank, cfg.top_k
            ))
        }
    });

    add!("pipeline_in_process", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            use novium_virt_llm::engine::pipeline::{
                forward_pipeline, PipelineConfig, StageConfig,
            };
            let mut a = load_engine(&model, false, 2048, None)?;
            let b = load_engine(&model, false, 2048, None)?;
            let layers = a.model.config().num_layers;
            let ids = a.tokenizer.encode(&prompt);
            let hidden = a.embed(ids[0]);
            let cfg = PipelineConfig {
                stages: vec![
                    StageConfig {
                        peer_endpoint: String::new(),
                        start_layer: 0,
                        end_layer: layers / 2,
                    },
                    StageConfig {
                        peer_endpoint: String::new(),
                        start_layer: layers / 2,
                        end_layer: layers,
                    },
                ],
                rank: 0,
                listen: "127.0.0.1:0".into(),
                max_seq_len: 64,
            };
            let out = forward_pipeline(&cfg, vec![a, b], &hidden, ids[0], 0, 77)?;
            assert_eq!(out.len(), 1024);
            assert!(out.iter().all(|v| v.is_finite()));
            Ok(format!("pipeline out dim={}", out.len()))
        }
    });

    add!("pd_disaggregation_local", {
        let model = model.clone();
        let prompt = prompt.clone();
        move || {
            use novium_virt_llm::engine::disaggregated::{
                DisaggregatedEngine, DisaggregationConfig,
            };
            let prefill = load_engine(&model, false, 2048, None)?;
            let decode = load_engine(&model, false, 2048, None)?;
            let mut pd = DisaggregatedEngine::new(prefill, decode, DisaggregationConfig::default());
            let ids = pd.prefill.tokenizer.encode(&prompt);
            let req = pd.prefill.req_id;
            let _ = pd.prefill.prefill(&ids)?;
            let copied = pd.local_transfer(req)?;
            assert!(copied > 0, "no KV blocks transferred");
            Ok(format!("transferred {copied} KV blocks"))
        }
    });

    add!("edge_profile_math", {
        move || {
            use novium_virt_core::{estimate_kv_bytes, fits_in_memory, EdgeTier};
            let p = EdgeProfile::default();
            assert!(p.kv_blocks > 0 && p.max_batch > 0);
            assert!(fits_in_memory(
                &p,
                0,
                p.kv_blocks as u64 * p.kv_block_bytes as u64
            ));
            let kv = estimate_kv_bytes(&p, 28, 1024, 512);
            assert!(kv > 0);
            Ok(format!(
                "tier={:?}, kv_blocks={}, kv_bytes={kv}",
                p.tier, p.kv_blocks
            ))
        }
    });

    // ---- local-network (loopback) paths -----------------------------------
    add!("http_guided_response_format", {
        let model = model.clone();
        move || {
            use novium_virt_llm::engine::batch::RequestOptions;
            use novium_virt_serve::{guided_from_response_format, GenParams, GuidedSpec};

            // Parse OpenAI-style response_format into a GuidedSpec.
            let j: serde_json::Value = serde_json::from_str(
                r#"{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}}}"#,
            )?;
            assert!(matches!(
                guided_from_response_format(&j),
                Some(GuidedSpec::Json(_))
            ));
            let r: serde_json::Value =
                serde_json::from_str(r#"{"type":"regex","pattern":"[0-9]{3}"}"#)?;
            assert!(matches!(
                guided_from_response_format(&r),
                Some(GuidedSpec::Regex(_))
            ));

            // GenParams carries the guided spec through into a batch request.
            let gp = GenParams {
                temperature: Some(0.0),
                max_tokens: Some(8),
                guided: guided_from_response_format(&j),
                ..GenParams::default()
            };
            assert!(gp.guided.is_some());

            // The batch engine applies per-request state: JSON output starts '{'.
            let mut e = load_engine(&model, false, 2048, None)?;
            e.params.temperature = 0.0;
            let ids = e.tokenizer.encode("Return a record");
            let batch =
                novium_virt_llm::BatchEngine::new(e, novium_virt_llm::BatchConfig::default());
            let (_id, mut rx) = batch.submit_with_options(
                ids,
                SamplingParams::deterministic(5),
                RequestOptions {
                    max_tokens: 12,
                    guided: gp.guided.clone(),
                    ..RequestOptions::default()
                },
            );
            let mut text = String::new();
            for _ in 0..500 {
                batch.tick()?;
                while let Ok(ev) = rx.try_recv() {
                    text.push_str(&ev.text);
                    if ev.finish {
                        break;
                    }
                }
                if !text.is_empty() && text.trim_start().starts_with('{') {
                    break;
                }
            }
            assert!(
                text.trim_start().starts_with('{'),
                "HTTP-guided batch output must start with '{{', got {text:?}"
            );
            Ok(format!(
                "guided spec parsed + applied, out={:?}",
                &text[..text.len().min(40)]
            ))
        }
    });

    add!("extended_samplers", {
        move || {
            use novium_virt_llm::sampling::sample;
            use std::cell::Cell;
            let logits = [0.0f32, 1.0, 5.0, 4.9];
            let mut rng = rand::rngs::StdRng::seed_from_u64(7);
            use rand::SeedableRng;

            let base = SamplingParams {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                ..SamplingParams::default()
            };
            let plain = sample(&logits, &base, &mut rng, &[]);

            // DRY suppresses a repeated token.
            let mut dry = base.clone();
            dry.dry_multiplier = 20.0;
            dry.dry_penalty_last_n = 256;
            let dry_out = sample(&logits, &dry, &mut rng, &[2, 2, 2, 2, 2, 2]);
            assert_ne!(dry_out, 2, "DRY should suppress the repeated token");

            // XTC excludes high-probability choices.
            let xtc = SamplingParams {
                xtc_probability: 1.0,
                xtc_threshold: 0.01,
                ..base.clone()
            };
            let xtc_out = sample(&logits, &xtc, &mut rng, &[]);
            assert!(xtc_out < 2, "XTC should exclude top choices, got {xtc_out}");

            // Mirostat keeps state across draws.
            let ms = SamplingParams {
                mirostat: 2,
                mirostat_tau: 4.0,
                mirostat_eta: 0.1,
                mirostat_mu: Cell::new(0.0),
                ..base.clone()
            };
            for _ in 0..3 {
                sample(&logits, &ms, &mut rng, &[]);
            }
            assert!(ms.mirostat_mu.get() > 0.0, "mirostat mu should update");

            // Top-A and dynamic temperature run without panics and stay in range.
            let ext = SamplingParams {
                top_a: 0.5,
                dynatemp_min: 0.5,
                dynatemp_max: 1.5,
                ..base
            };
            for _ in 0..4 {
                let t = sample(&logits, &ext, &mut rng, &[]);
                assert!(t < 4);
            }
            Ok(format!(
                "DRY={dry_out}, XTC={xtc_out}, plain={plain}, mu={:.2}",
                ms.mirostat_mu.get()
            ))
        }
    });

    add!("jump_forward_and_ebnf", {
        move || {
            use novium_virt_llm::sampling::guided::{GuidedMode, GuidedState};

            // EBNF grammar compiles and constrains tokens.
            let mut state = GuidedState::new(&GuidedMode::Ebnf(r#"word = "h" "i";"#.to_string()))?;
            let vocab: Vec<String> = "h i x".split(' ').map(|s| s.to_string()).collect();
            let forced = state.forced_tokens(&vocab, 4);
            assert_eq!(
                forced,
                vec![0, 1],
                "jump-forward should emit forced 'h','i'"
            );
            // Advancing the real state through the same span reaches completion.
            state.advance("h");
            state.advance("i");
            assert!(state.is_complete(), "grammar should complete after 'h','i'");

            // When multiple tokens are allowed, jump-forward emits nothing.
            let state2 = GuidedState::new(&GuidedMode::Ebnf(r#"choice = "a" | "b";"#.to_string()))?;
            let vocab2: Vec<String> = "a b x".split(' ').map(|s| s.to_string()).collect();
            assert!(state2.forced_tokens(&vocab2, 4).is_empty());
            Ok(format!("jump-forward emitted {:?}", forced))
        }
    });

    add!("async_priority_lanes", {
        let model = model.clone();
        move || {
            use novium_virt_kernels::parallel::{parallel_run, submit};
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Arc;

            // Engine label check: decode entry is urgent, prefill is normal.
            let mut e = load_engine(&model, false, 2048, None)?;
            let ids = e.tokenizer.encode("The capital of France is");
            let _ = e.decode_step(ids[0], 0)?;
            assert_eq!(e.cpu_priority, 1, "decode_step must use the urgent lane");
            let _ = e.prefill_chunk(&ids, 0, e.req_id)?;
            assert_eq!(e.cpu_priority, 0, "prefill_chunk must use the normal lane");

            // Async submission + priority: hold all workers with blockers,
            // queue both batches, then release — urgent must run first.
            let order = Arc::new(std::sync::Mutex::new(Vec::new()));
            let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
            let release = Arc::new(std::sync::Mutex::new(release_rx));
            let started = Arc::new(AtomicUsize::new(0));
            let mut blockers = Vec::new();
            for _ in 0..3 {
                let st = started.clone();
                let rel = release.clone();
                blockers.push(move || {
                    st.fetch_add(1, Ordering::SeqCst);
                    if let Ok(guard) = rel.lock() {
                        let _ = guard.recv();
                    }
                });
            }
            let bb = submit(1, blockers);
            while started.load(Ordering::SeqCst) < 3 {
                std::thread::yield_now();
            }
            let mut normal = Vec::new();
            for i in 0..6 {
                let o = order.clone();
                normal.push(move || {
                    if let Ok(mut guard) = o.lock() {
                        guard.push(format!("n{i}"));
                    }
                });
            }
            let nb = submit(0, normal);
            let mut urgent = Vec::new();
            for i in 0..6 {
                let o = order.clone();
                urgent.push(move || {
                    if let Ok(mut guard) = o.lock() {
                        guard.push(format!("u{i}"));
                    }
                });
            }
            let ub = submit(1, urgent);
            for _ in 0..3 {
                let _ = release_tx.send(());
            }
            bb.wait();
            ub.wait();
            nb.wait();
            let seq = order.lock().map(|g| g.clone()).unwrap_or_default();
            assert_eq!(seq.len(), 12);
            let first_urgent = seq
                .iter()
                .position(|x| x.starts_with('u'))
                .unwrap_or(usize::MAX);
            let last_normal = seq.iter().rposition(|x| x.starts_with('n')).unwrap_or(0);
            assert!(
                first_urgent < last_normal,
                "urgent jobs should pre-empt normal: {seq:?}"
            );

            let counter = Arc::new(AtomicUsize::new(0));
            let mut jobs = Vec::new();
            for _ in 0..12 {
                let c = counter.clone();
                jobs.push(move || {
                    c.fetch_add(1, Ordering::SeqCst);
                });
            }
            parallel_run(3, 0, jobs);
            assert_eq!(counter.load(Ordering::SeqCst), 12);
            Ok(format!(
                "decode=urgent, prefill=normal, urgent-first={first_urgent}<{last_normal}"
            ))
        }
    });

    add!("context_fabric_pubsub", {
        move || {
            use novium_context_fabric::{
                decode_kv_frame, encode_block_tag, encode_kv_frame, ContextFabric,
            };
            use std::io::{Read, Write};
            use std::net::TcpListener;
            use std::thread;

            let mut fabric = ContextFabric::new(32, 8).with_blocks_per_layer(2);
            fabric.create("src", 1, 0xabcd)?;
            let req = fabric
                .get("src")
                .ok_or_else(|| anyhow!("missing src"))?
                .owner_req_id;
            fabric
                .store_mut()
                .get_block_mut(req, 0, 0)
                .ok_or_else(|| anyhow!("missing fabric block 0"))?
                .data
                .fill(3);
            fabric
                .store_mut()
                .get_block_mut(req, 0, 1)
                .ok_or_else(|| anyhow!("missing fabric block 1"))?
                .data
                .fill(7);

            let listener = TcpListener::bind("127.0.0.1:0")?;
            let addr = format!("127.0.0.1:{}", listener.local_addr()?.port());
            let publisher = thread::spawn(move || -> Result<()> {
                for _ in 0..2 {
                    let (mut stream, _) = listener.accept()?;
                    let mut len = [0u8; 8];
                    stream.read_exact(&mut len)?;
                    let mut frame = vec![0u8; u64::from_le_bytes(len) as usize];
                    stream.read_exact(&mut frame)?;
                    let (peer_req, _, data) = decode_kv_frame(&frame)?;
                    assert_eq!(peer_req, req);
                    assert_eq!(data.len(), 32);
                }
                Ok(())
            });
            let bytes = fabric.publish("src", &addr)?;
            assert_eq!(bytes, 64, "unexpected published byte count");
            publisher
                .join()
                .map_err(|_| anyhow!("publisher thread panicked"))??;

            let listener2 = TcpListener::bind("127.0.0.1:0")?;
            let addr2 = format!("127.0.0.1:{}", listener2.local_addr()?.port());
            let subscriber = thread::spawn(move || -> Result<()> {
                for pos in 0..2usize {
                    let (mut stream, _) = listener2.accept()?;
                    let frame = encode_kv_frame(999, encode_block_tag(0, pos), &vec![11u8; 32]);
                    stream.write_all(&(frame.len() as u64).to_le_bytes())?;
                    stream.write_all(&frame)?;
                    stream.flush()?;
                }
                Ok(())
            });
            let id = fabric.subscribe_with("dst", &addr2, 1, 2)?;
            subscriber
                .join()
                .map_err(|_| anyhow!("subscriber thread panicked"))??;
            assert!(fabric.get("dst").is_some());
            Ok(format!("published {bytes}B, subscribed id={:?}", id))
        }
    });

    add!("pd_disaggregation_network", {
        let model = model.clone();
        move || {
            use novium_virt_llm::engine::disaggregated::{
                DisaggregatedEngine, DisaggregationConfig,
            };
            let prefill = load_engine(&model, false, 2048, None)?;
            let decode = load_engine(&model, false, 2048, None)?;
            let mut pd = DisaggregatedEngine::new(prefill, decode, DisaggregationConfig::default());
            let (port, _receiver) = pd.start_kv_receiver()?;
            pd.config.decode_endpoint = format!("127.0.0.1:{port}");
            let ids = pd.prefill.tokenizer.encode("The capital of France is");
            let req = pd.prefill.req_id;
            let hidden = pd.prefill_and_export(&ids, req)?;
            assert_eq!(hidden.len(), 1024);
            std::thread::sleep(std::time::Duration::from_millis(400));
            let blocks = pd
                .decode_mut()
                .kv_store
                .tables
                .get(&(req, 0))
                .map(|t| t.blocks.len())
                .unwrap_or(0);
            assert!(blocks > 0, "no KV blocks imported on the decode side");
            Ok(format!(
                "hidden={}, decode layer-0 blocks={blocks}",
                hidden.len()
            ))
        }
    });

    add!("cluster_collectives_loopback", {
        move || {
            use novium_virt_execution::cluster::{ClusterConfig, ClusterSession};
            use novium_virt_rdma::collectives::{
                all_gather, all_reduce, barrier, broadcast, reduce_scatter, CollState,
            };
            use std::sync::Arc;
            use std::thread;

            fn cluster() -> Result<(Vec<ClusterSession>, Vec<String>)> {
                let state = Arc::new(CollState::new(2));
                let (port, _server) =
                    novium_virt_rdma::serve_tcp("127.0.0.1:0", CollState::handler(state))?;
                thread::sleep(std::time::Duration::from_millis(40));
                let endpoint = format!("127.0.0.1:{port}");
                let peers = vec![endpoint.clone(), endpoint.clone()];
                let sessions = (0..2)
                    .map(|rank| {
                        ClusterSession::without_server(ClusterConfig {
                            peers: peers.clone(),
                            rank,
                            endpoint: endpoint.clone(),
                        })
                    })
                    .collect();
                Ok((sessions, peers))
            }

            // all_reduce: [1,2] + [10,20] = [11,22]
            let (s, peers) = cluster()?;
            let p = peers.clone();
            let h = thread::spawn(move || all_reduce(&p, 0, &[1.0, 2.0]));
            let r1 = all_reduce(&peers, 1, &[10.0, 20.0])?;
            let r0 = h.join().map_err(|_| anyhow!("rank0 thread panicked"))??;
            assert_eq!(r0, vec![11.0, 22.0]);
            assert_eq!(r1, vec![11.0, 22.0]);

            // all_gather
            let (s, peers) = cluster()?;
            let _ = s;
            let p = peers.clone();
            let h = thread::spawn(move || all_gather(&p, 0, &[1.0, 2.0]));
            let g1 = all_gather(&peers, 1, &[10.0, 20.0])?;
            let g0 = h.join().map_err(|_| anyhow!("rank0 thread panicked"))??;
            assert_eq!(g0, vec![1.0, 2.0, 10.0, 20.0]);
            assert_eq!(g0, g1);

            // reduce_scatter
            let (s, peers) = cluster()?;
            let _ = s;
            let p = peers.clone();
            let h = thread::spawn(move || reduce_scatter(&p, 0, &[1.0, 2.0]));
            let rs1 = reduce_scatter(&peers, 1, &[10.0, 20.0])?;
            let rs0 = h.join().map_err(|_| anyhow!("rank0 thread panicked"))??;
            assert_eq!(rs0, vec![11.0]);
            assert_eq!(rs1, vec![22.0]);

            // broadcast from root=1
            let (s, peers) = cluster()?;
            let _ = s;
            let p = peers.clone();
            let h = thread::spawn(move || broadcast(&p, 0, 1, &[]));
            let b1 = broadcast(&peers, 1, 1, &[7.0, 8.0])?;
            let b0 = h.join().map_err(|_| anyhow!("rank0 thread panicked"))??;
            assert_eq!(b0, vec![7.0, 8.0]);
            assert_eq!(b1, vec![7.0, 8.0]);

            // barrier
            let (s, peers) = cluster()?;
            let _ = s;
            let p = peers.clone();
            let h = thread::spawn(move || barrier(&p, 0));
            barrier(&peers, 1)?;
            h.join().map_err(|_| anyhow!("rank0 thread panicked"))??;
            Ok("all_reduce, all_gather, reduce_scatter, broadcast, barrier OK".into())
        }
    });

    add!("expert_parallel_exchange_loopback", {
        move || {
            use novium_virt_execution::cluster::{ClusterConfig, ClusterSession};
            use novium_virt_llm::engine::expert_parallel::{distributed_moe, ExpertParallelConfig};
            use novium_virt_rdma::collectives::CollState;
            use std::sync::Arc;
            use std::thread;

            let state = Arc::new(CollState::new(2));
            let (port, _server) =
                novium_virt_rdma::serve_tcp("127.0.0.1:0", CollState::handler(state))?;
            thread::sleep(std::time::Duration::from_millis(40));
            let endpoint = format!("127.0.0.1:{port}");
            let peers = vec![endpoint.clone(), endpoint.clone()];
            let sessions: Vec<ClusterSession> = (0..2)
                .map(|rank| {
                    ClusterSession::without_server(ClusterConfig {
                        peers: peers.clone(),
                        rank,
                        endpoint: endpoint.clone(),
                    })
                })
                .collect();

            let tokens = vec![vec![1.0f32, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0]];
            let logits = vec![0.1f32, 0.9, 0.2, 0.8, 0.7, 0.3, 0.6, 0.4];
            let cfg0 = ExpertParallelConfig::new(2, 0, 4, 2);
            let cfg1 = ExpertParallelConfig::new(2, 1, 4, 2);
            let mut session_iter = sessions.into_iter();
            let s0 = session_iter
                .next()
                .ok_or_else(|| anyhow!("no rank0 session"))?;
            let s1 = session_iter
                .next()
                .ok_or_else(|| anyhow!("no rank1 session"))?;
            let tk = tokens.clone();
            let lg = logits.clone();
            let compute = |expert: usize, _token: usize, x: &[f32]| -> Result<Vec<f32>> {
                Ok(x.iter().map(|v| v * (expert as f32 + 1.0)).collect())
            };
            let h = thread::spawn(move || distributed_moe(&tk, &lg, &cfg0, &s0, compute));
            let r1 = distributed_moe(&tokens, &logits, &cfg1, &s1, compute)?;
            let r0 = h.join().map_err(|_| anyhow!("rank0 thread panicked"))??;
            assert_eq!(r0, r1, "cross-rank MoE results differ");
            assert_eq!(r0.len(), 8);
            Ok(format!("distributed_moe output dim={}", r0.len()))
        }
    });

    // ---- run all ----------------------------------------------------------
    let mut passed = 0usize;
    let mut failed = Vec::new();
    let selected: Vec<_> = checks
        .iter()
        .filter(|(name, _)| filter.is_empty() || name.contains(filter))
        .collect();
    for (name, f) in &selected {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f()));
        match result {
            Ok(Ok(detail)) => {
                passed += 1;
                println!("[PASS] {name:<24} {detail}");
            }
            Ok(Err(e)) => {
                println!("[FAIL] {name:<24} {e:#}");
                failed.push(*name);
            }
            Err(_) => {
                println!("[FAIL] {name:<24} check panicked");
                failed.push(*name);
            }
        }
    }
    println!("\nfeature-check: {}/{} passed", passed, selected.len());
    if failed.is_empty() {
        Ok(())
    } else {
        Err(anyhow!("failed checks: {}", failed.join(", ")))
    }
}
