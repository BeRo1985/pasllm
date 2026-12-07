(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Loader.Gemma4Config;

{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Loader.GGUF;

procedure Gemma4Validate(const aRoot:TPasJSONItemObject);
procedure Gemma4GGUFConfig(const aGGUF,aProjector:TPasLLMGGUF;const aRoot,aText:TPasJSONItemObject);

implementation

uses SysUtils,PasLLM.Types;

// E4B/E2B share a dense causal decoder with per-layer token embeddings.
procedure Gemma4Validate(const aRoot:TPasJSONItemObject);
var Text:TPasJSONItemObject;
begin

 Text:=aRoot.Properties['text_config'] as TPasJSONItemObject;
 if not assigned(Text) then begin
  raise EConvertError.Create('Missing Gemma 4 text configuration');
 end;
 if TPasJSON.GetBoolean(Text.Properties['enable_moe_block'],false) or
    (TPasJSON.GetInt64(Text.Properties['num_experts'],0)>0) then begin
  raise EConvertError.Create('Gemma 4 MoE decoders are unsupported. Expected dense E4B or E2B');
 end;
 if TPasJSON.GetInt64(Text.Properties['hidden_size_per_layer_input'],0)<=0 then begin
  raise EConvertError.Create('Gemma 4 requires the E4B/E2B per-layer token embeddings');
 end;
 if TPasJSON.GetBoolean(Text.Properties['attention_k_eq_v'],false) or
    TPasJSON.GetBoolean(Text.Properties['attention_bias'],false) or
    (TPasJSON.GetString(Text.Properties['use_bidirectional_attention'],'')<>'') then begin
  raise EConvertError.Create('Gemma 4 requires causal E4B/E2B attention with separate key and value projections');
 end;

end;

procedure Gemma4GGUFConfig(const aGGUF,aProjector:TPasLLMGGUF;const aRoot,aText:TPasJSONItemObject);
const Model='gemma4.';
var Flags:TPasLLMGGUFValue;
    Types:TPasJSONItemArray;
    RoPE,Params,Vision,Audio:TPasJSONItemObject;
    Index:TPasLLMInt32;

 procedure Number(const aObject:TPasJSONItemObject;const aKey:string;const aValue:TPasLLMDouble);
 begin
  aObject.Add(aKey,TPasJSONItemNumber.Create(aValue));
 end;

begin

 Number(aText,'num_experts',aGGUF.GetInteger(Model+'expert_count',0));
 Number(aText,'hidden_size_per_layer_input',aGGUF.GetInteger(Model+'embedding_length_per_layer_input',0));
 Gemma4Validate(aRoot);

 Flags:=aGGUF.FindValue(Model+'attention.sliding_window_pattern');
 if not assigned(Flags) then begin
  raise EConvertError.Create('Missing Gemma 4 sliding window pattern');
 end;
 Types:=TPasJSONItemArray.Create;
 aText.Add('layer_types',Types);
 for Index:=0 to Flags.Count-1 do begin
  if Flags.IntegerItems[Index]<>0 then begin
   Types.Add(TPasJSONItemString.Create('sliding_attention'));
  end else begin
   Types.Add(TPasJSONItemString.Create('full_attention'));
  end;
 end;

 Number(aText,'num_kv_shared_layers',aGGUF.GetInteger(Model+'attention.shared_kv_layers',0));
 Number(aText,'sliding_window',aGGUF.GetInteger(Model+'attention.sliding_window',512));
 Number(aText,'final_logit_softcapping',aGGUF.GetFloat(Model+'final_logit_softcapping',30.0));

 RoPE:=TPasJSONItemObject.Create;
 aText.Add('rope_parameters',RoPE);
 Params:=TPasJSONItemObject.Create;
 RoPE.Add('sliding_attention',Params);
 Number(Params,'rope_theta',aGGUF.GetFloat(Model+'rope.freq_base_swa',10000.0));
 Params:=TPasJSONItemObject.Create;
 RoPE.Add('full_attention',Params);
 Number(Params,'rope_theta',aGGUF.GetFloat(Model+'rope.freq_base',1000000.0));
 Number(Params,'partial_rotary_factor',0.25);

 Number(aRoot,'image_token_id',258880);
 Number(aRoot,'boi_token_id',255999);
 Number(aRoot,'eoi_token_id',258882);
 Number(aRoot,'audio_token_id',258881);
 Number(aRoot,'boa_token_id',256000);
 Number(aRoot,'eoa_token_id',258883);

 if not assigned(aProjector) then begin
  exit;
 end;

 if aProjector.GetBoolean('clip.has_vision_encoder') then begin
  if aProjector.GetString('clip.vision.projector_type','')<>'gemma4v' then begin
   raise EConvertError.Create('Expected a Gemma 4 vision projector');
  end;
  Vision:=TPasJSONItemObject.Create;
  aRoot.Add('vision_config',Vision);
  Number(Vision,'hidden_size',aProjector.GetInteger('clip.vision.embedding_length',768));
  Number(Vision,'num_attention_heads',aProjector.GetInteger('clip.vision.attention.head_count',12));
  Number(Vision,'num_hidden_layers',aProjector.GetInteger('clip.vision.block_count',16));
  Number(Vision,'patch_size',aProjector.GetInteger('clip.vision.patch_size',16));
  Number(Vision,'pooling_kernel_size',3);
  Number(Vision,'default_output_length',280);
  Number(Vision,'rms_norm_eps',aProjector.GetFloat('clip.vision.attention.layer_norm_epsilon',1e-6));
 end;

 if aProjector.GetBoolean('clip.has_audio_encoder') then begin
  if aProjector.GetString('clip.audio.projector_type','')<>'gemma4a' then begin
   raise EConvertError.Create('Expected a Gemma 4 audio projector');
  end;
  Audio:=TPasJSONItemObject.Create;
  aRoot.Add('audio_config',Audio);
  Number(Audio,'hidden_size',aProjector.GetInteger('clip.audio.embedding_length',1024));
  Number(Audio,'num_attention_heads',aProjector.GetInteger('clip.audio.attention.head_count',8));
  Number(Audio,'num_hidden_layers',aProjector.GetInteger('clip.audio.block_count',12));
  Number(Audio,'num_mel_bins',aProjector.GetInteger('clip.audio.num_mel_bins',128));
  // E4B's released HF configuration uses this epsilon for convolution and conformer norms.
  Number(Audio,'rms_norm_eps',1e-6);
 end;

end;

end.
