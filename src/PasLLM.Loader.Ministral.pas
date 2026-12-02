(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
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
unit PasLLM.Loader.Ministral;
{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Loader.GGUF,PasLLM.Loader.LanguageTypes;

procedure MinistralGGUFConfig(const aGGUF,aProjector:TPasLLMGGUF;const aRoot,aText:TPasJSONItemObject);
function MinistralLayout(const aName:string;const aConfig:TPasJSONItemObject;const aFind:TPasLLMFindGGUFTensor):TPasLLMGGUFLayout;

implementation

uses SysUtils,Classes,PasLLM.Types;

procedure MinistralGGUFConfig(const aGGUF,aProjector:TPasLLMGGUF;const aRoot,aText:TPasJSONItemObject);
const Prefix='mistral3.';
      Clip='clip.vision.';
var Rope,Vision,Processor:TPasJSONItemObject;

 procedure Channels(const aName:string);
 var Data:TPasLLMGGUFValue;
     Items:TPasJSONItemArray;
     Index:TPasLLMInt32;
 begin

  Data:=aProjector.FindValue(Clip+aName);
  if assigned(Data) then begin

   if (Data.ValueType<>TPasLLMGGUFValueType.Arr) or (Data.Count<>3) then begin
    raise EReadError.Create('Expected three Ministral image channels');
   end;

   Items:=TPasJSONItemArray.Create;
   Processor.Add(aName,Items);
   for Index:=0 to 2 do begin
    Items.Add(TPasJSONItemNumber.Create(Data.FloatItems[Index]));
   end;

  end;

 end;

begin

 // The text model combines YaRN frequencies with position-dependent query temperature.
 Rope:=TPasJSONItemObject.Create;
 aText.Add('rope_parameters',Rope);
 Rope.Add('rope_type',TPasJSONItemString.Create(aGGUF.GetString(Prefix+'rope.scaling.type','yarn')));
 Rope.Add('rope_theta',TPasJSONItemNumber.Create(aGGUF.GetFloat(Prefix+'rope.freq_base',1000000.0)));
 Rope.Add('factor',TPasJSONItemNumber.Create(aGGUF.GetFloat(Prefix+'rope.scaling.factor',1.0)));
 Rope.Add('beta_fast',TPasJSONItemNumber.Create(aGGUF.GetFloat(Prefix+'rope.scaling.yarn_beta_fast',32.0)));
 Rope.Add('beta_slow',TPasJSONItemNumber.Create(aGGUF.GetFloat(Prefix+'rope.scaling.yarn_beta_slow',1.0)));
 Rope.Add('original_max_position_embeddings',TPasJSONItemNumber.Create(aGGUF.GetInteger(Prefix+'rope.scaling.original_context_length',16384)));
 Rope.Add('llama_4_scaling_beta',TPasJSONItemNumber.Create(aGGUF.GetFloat(Prefix+'attention.temperature_scale',0.0)));
 Rope.Add('mscale',TPasJSONItemNumber.Create(1.0));
 Rope.Add('mscale_all_dim',TPasJSONItemNumber.Create(aGGUF.GetFloat(Prefix+'rope.scaling.yarn_log_multiplier',1.0)));
 aRoot.Add('image_token_index',TPasJSONItemNumber.Create(10));

 if assigned(aProjector) then begin

  // Keep the patch grid and preprocessing dimensions alongside the decoder configuration.
  Vision:=TPasJSONItemObject.Create;
  aRoot.Add('vision_config',Vision);
  Vision.Add('hidden_size',TPasJSONItemNumber.Create(aProjector.GetInteger(Clip+'embedding_length')));
  Vision.Add('intermediate_size',TPasJSONItemNumber.Create(aProjector.GetInteger(Clip+'feed_forward_length')));
  Vision.Add('num_attention_heads',TPasJSONItemNumber.Create(aProjector.GetInteger(Clip+'attention.head_count')));
  Vision.Add('num_hidden_layers',TPasJSONItemNumber.Create(aProjector.GetInteger(Clip+'block_count')));
  Vision.Add('patch_size',TPasJSONItemNumber.Create(aProjector.GetInteger(Clip+'patch_size')));
  Vision.Add('image_size',TPasJSONItemNumber.Create(aProjector.GetInteger(Clip+'image_size')));
  Vision.Add('rope_theta',TPasJSONItemNumber.Create(aProjector.GetFloat('clip.rope.freq_base',10000.0)));
  aRoot.Add('spatial_merge_size',TPasJSONItemNumber.Create(aProjector.GetInteger(Clip+'spatial_merge_size',2)));

  // Keep the channel normalization with the image processor.
  Processor:=TPasJSONItemObject.Create;
  aRoot.Add('processor_config',Processor);
  Channels('image_mean');
  Channels('image_std');

 end;

end;

function MinistralLayout(const aName:string;const aConfig:TPasJSONItemObject;const aFind:TPasLLMFindGGUFTensor):TPasLLMGGUFLayout;
const Language='language_model.model.';
      Vision='vision_tower.';
      Projector='multi_modal_projector.';
var Name,Prefix,Tail:string;
    Dot,Index:TPasLLMInt32;
    Visual:boolean;
begin

 result:=Default(TPasLLMGGUFLayout);
 Name:='';
 if (aName=Language+'embed_tokens.weight') or (aName='model.language_model.embed_tokens.weight') then begin
  Name:='token_embd.weight';
 end else if aName=Language+'norm.weight' then begin
  Name:='output_norm.weight';
 end else if aName='lm_head.weight' then begin
  Name:='output.weight';
 end else if aName=Vision+'patch_conv.weight' then begin
  Name:='v.patch_embd.weight';
 end else if aName=Vision+'ln_pre.weight' then begin
  Name:='v.pre_ln.weight';
 end else if aName=Projector+'norm.weight' then begin
  Name:='mm.input_norm.weight';
 end else if aName=Projector+'patch_merger.merging_layer.weight' then begin
  Name:='mm.patch_merger.weight';
 end else if aName=Projector+'linear_1.weight' then begin
  Name:='mm.1.weight';
 end else if aName=Projector+'linear_2.weight' then begin
  Name:='mm.2.weight';
 end else begin

  // Resolve the block number and distinguish language blocks from vision blocks.
  Prefix:=Language+'layers.';
  Visual:=pos(Vision+'transformer.layers.',aName)=1;
  if Visual then begin
   Prefix:=Vision+'transformer.layers.';
  end;
  if pos(Prefix,aName)<>1 then begin
   exit;
  end;

  Tail:=copy(aName,length(Prefix)+1,MaxInt);
  Dot:=pos('.',Tail);
  if (Dot<=1) or (StrToIntDef(copy(Tail,1,Dot-1),-1)<0) then begin
   exit;
  end;
  Prefix:='blk.'+copy(Tail,1,Dot);
  if Visual then begin
   Prefix:='v.'+Prefix;
  end;
  Tail:=copy(Tail,Dot+1,MaxInt);

  // Translate the remaining normalization or projection name inside that block.
  if Tail='input_layernorm.weight' then begin
   Name:='attn_norm.weight';
  end else if Tail='post_attention_layernorm.weight' then begin
   Name:='ffn_norm.weight';
  end else if Tail='attention_norm.weight' then begin
   Name:='ln1.weight';
  end else if Tail='ffn_norm.weight' then begin
   Name:='ln2.weight';
  end else begin
   Dot:=pos('.',Tail);
   Tail:=copy(Tail,Dot+1,MaxInt);
   if Tail='q_proj.weight' then begin
    Name:='attn_q.weight';
   end else if Tail='k_proj.weight' then begin
    Name:='attn_k.weight';
   end else if Tail='v_proj.weight' then begin
    Name:='attn_v.weight';
   end else if Tail='o_proj.weight' then begin
    if Visual then begin
     Name:='attn_out.weight';
    end else begin
     Name:='attn_output.weight';
    end;
   end else if Tail='gate_proj.weight' then begin
    Name:='ffn_gate.weight';
   end else if Tail='up_proj.weight' then begin
    Name:='ffn_up.weight';
   end else if Tail='down_proj.weight' then begin
    Name:='ffn_down.weight';
   end else begin
    exit;
   end;
  end;
  Name:=Prefix+Name;

 end;

 // Q/K rows stay contiguous in GGUF. The rotary kernel consumes their interleaved layout.
 result.Tensor:=aFind(Name);
 if assigned(result.Tensor) then begin
  SetLength(result.Dims,result.Tensor.CountDimensions);
  for Index:=0 to length(result.Dims)-1 do begin
   result.Dims[Index]:=result.Tensor.Dimensions[(length(result.Dims)-1)-Index];
  end;
 end;

end;

end.
