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
unit PasLLM.Loader.InklingConfig;

{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Loader.GGUF;

procedure InklingGGUFConfig(const aGGUF,aProjector:TPasLLMGGUF;const aRoot,aText:TPasJSONItemObject);

implementation

uses SysUtils,PasLLM.Types;

// Translate the architecture's text metadata and the optional independent vision projector configuration.
procedure InklingGGUFConfig(const aGGUF,aProjector:TPasLLMGGUF;const aRoot,aText:TPasJSONItemObject);
const Model='inkling2_loop.';
      Clip='clip.vision.';
var Loop,Vision:TPasJSONItemObject;
    Flags:TPasLLMGGUFValue;
    Local:TPasJSONItemArray;
    Index,Patch:TPasLLMInt32;

 procedure Number(const aObject:TPasJSONItemObject;const aKey:string;const aValue:TPasLLMDouble);
 begin
  aObject.Add(aKey,TPasJSONItemNumber.Create(aValue));
 end;

begin

 Loop:=TPasJSONItemObject.Create;
 aText.Add('loop_config',Loop);
 Number(Loop,'core_start',aGGUF.GetInteger(Model+'loop.start',6));
 Number(Loop,'core_end',aGGUF.GetInteger(Model+'loop.end',18));
 Number(Loop,'num_passes',aGGUF.GetInteger(Model+'loop.count',3));
 Number(Loop,'gate_rank',aGGUF.GetInteger(Model+'loop.gate_rank',64));

 Number(aText,'n_layers_per_attn_res_block',aGGUF.GetInteger(Model+'attn_res.block_size',6));
 Number(aText,'sconv_kernel_size',aGGUF.GetInteger(Model+'shortconv.l_cache',4));
 Number(aText,'sliding_window_size',aGGUF.GetInteger(Model+'attention.sliding_window',1024));
 Number(aText,'d_rel',aGGUF.GetInteger(Model+'attention.relative_length',16));
 Number(aText,'rel_extent',aGGUF.GetInteger(Model+'attention.relative_extent',1024));
 Number(aText,'qk_l2_clip_threshold',aGGUF.GetFloat(Model+'attention.qk_clip',22.627416997969522));
 Number(aText,'rel_l2_clip_threshold',aGGUF.GetFloat(Model+'attention.relative_clip',8.0));
 Number(aText,'log_scaling_n_floor',aGGUF.GetInteger(Model+'attention.log_scale_floor',8192));
 Number(aText,'log_scaling_alpha',aGGUF.GetFloat(Model+'attention.log_scale_alpha',0.1));
 Number(aText,'num_experts_per_tok',aGGUF.GetInteger(Model+'expert_used_count',8));
 Number(aText,'n_routed_experts',aGGUF.GetInteger(Model+'expert_count',128));
 Number(aText,'route_scale',aGGUF.GetFloat(Model+'expert_weights_scale',8.0));
 Number(aText,'mlp_gate_softcap',aGGUF.GetFloat(Model+'activation.situ_beta',4.0));
 Number(aText,'mlp_up_softcap',aGGUF.GetFloat(Model+'activation.situ_linear_beta',25.0));
 Number(aText,'final_logit_softcapping',aGGUF.GetFloat(Model+'final_logit_softcapping',30.0));
 Number(aText,'unpadded_vocab_size',aGGUF.GetInteger(Model+'vocab_size_unpadded',200058));

 Flags:=aGGUF.FindValue(Model+'attention.sliding_window_pattern');
 if assigned(Flags) then begin
  Local:=TPasJSONItemArray.Create;
  aText.Add('local_layer_ids',Local);
  for Index:=0 to Flags.Count-1 do begin
   if Flags.IntegerItems[Index]<>0 then begin
    Local.Add(TPasJSONItemNumber.Create(Index));
   end;
  end;
 end;

 if assigned(aProjector) then begin

  if aProjector.GetString(Clip+'projector_type','')<>'inkling2v' then begin
   raise EConvertError.Create('Expected an Inkling vision projector');
  end;
  Vision:=TPasJSONItemObject.Create;
  aRoot.Add('vision_config',Vision);
  Patch:=aProjector.GetInteger(Clip+'patch_size',20);
  if Patch<=0 then begin
   raise EConvertError.Create('Invalid Inkling vision patch size');
  end;

  Number(Vision,'native_patch_size',Patch);
  Number(Vision,'adapter_merge_size',aProjector.GetInteger(Clip+'spatial_merge_size',2));
  Number(Vision,'posemb_grid_size',aProjector.GetInteger(Clip+'image_size',640) div Patch);
  Number(Vision,'hidden_size',aProjector.GetInteger(Clip+'embedding_length',1024));
  Number(Vision,'num_attention_heads',aProjector.GetInteger(Clip+'attention.head_count',16));
  Number(Vision,'num_hidden_layers',aProjector.GetInteger(Clip+'block_count',23));
  Number(Vision,'text_hidden_size',aProjector.GetInteger(Clip+'projection_dim',2304));
  Number(Vision,'layer_norm_eps',aProjector.GetFloat(Clip+'attention.layer_norm_epsilon',1e-5));

 end;

end;

end.
