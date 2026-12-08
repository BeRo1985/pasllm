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
unit PasLLM.Loader.QwenConfig;
{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Loader.GGUF;

procedure QwenGGUFConfig(const aGGUF,aProjector:TPasLLMGGUF;const aRoot,aText:TPasJSONItemObject);

implementation

uses Classes,SysUtils,PasLLM.Types;

function IntegerItem(const aNumber:TPasLLMInt64):TPasJSONItem;
begin
 // Large integer constants must survive the JSON number representation exactly.
 if (aNumber<-(TPasLLMInt64(1) shl 53)) or (aNumber>(TPasLLMInt64(1) shl 53)) then begin
  result:=TPasJSONItemString.Create(IntToStr(aNumber));
 end else begin
  result:=TPasJSONItemNumber.Create(aNumber);
 end;
end;

function MetadataItem(const aValue:TPasLLMGGUFValue):TPasJSONItem;
var Index:TPasLLMInt32;
    Items:TPasJSONItemArray;
begin

 case aValue.ValueType of
  TPasLLMGGUFValueType.Bool:begin
   result:=TPasJSONItemBoolean.Create(aValue.AsBoolean);
  end;
  TPasLLMGGUFValueType.Str:begin
   result:=TPasJSONItemString.Create(aValue.AsString);
  end;
  TPasLLMGGUFValueType.F32,TPasLLMGGUFValueType.F64:begin
   result:=TPasJSONItemNumber.Create(aValue.AsFloat);
  end;
  TPasLLMGGUFValueType.Arr:begin
   if aValue.Count>High(TPasLLMInt32) then begin
    raise EReadError.Create('Qwen metadata array exceeds JSON indexing limits');
   end;
   Items:=TPasJSONItemArray.Create;
   try
    for Index:=0 to aValue.Count-1 do begin
     case aValue.ItemType of
      TPasLLMGGUFValueType.Bool:begin
       Items.Add(TPasJSONItemBoolean.Create(aValue.IntegerItems[Index]<>0));
      end;
      TPasLLMGGUFValueType.Str:begin
       Items.Add(TPasJSONItemString.Create(aValue.StringItems[Index]));
      end;
      TPasLLMGGUFValueType.F32,TPasLLMGGUFValueType.F64:begin
       Items.Add(TPasJSONItemNumber.Create(aValue.FloatItems[Index]));
      end;
      TPasLLMGGUFValueType.Arr:begin
       Items.Add(MetadataItem(aValue.Items[Index]));
      end;
      else begin
       Items.Add(IntegerItem(aValue.IntegerItems[Index]));
      end;
     end;
    end;
    result:=Items;
   except
    FreeAndNil(Items);
    raise;
   end;
  end;
  else begin
   result:=IntegerItem(aValue.AsInteger);
  end;
 end;

end;

procedure CopyField(const aFile:TPasLLMGGUF;const aKey:string;const aObject:TPasJSONItemObject;const aField:string);
var Value:TPasLLMGGUFValue;
begin
 Value:=aFile.FindValue(aKey);
 if assigned(Value) then begin
  aObject.Add(aField,MetadataItem(Value));
 end;
end;

procedure VisionConfig(const aProjector:TPasLLMGGUF;const aRoot:TPasJSONItemObject);
const Prefix='clip.vision.';
var Vision,Processor:TPasJSONItemObject;
    ImageSize,Patch:TPasLLMInt64;
begin

 Vision:=TPasJSONItemObject.Create;
 aRoot.Add('vision_config',Vision);
 Processor:=TPasJSONItemObject.Create;
 aRoot.Add('processor_config',Processor);

 CopyField(aProjector,Prefix+'block_count',Vision,'depth');
 CopyField(aProjector,Prefix+'attention.head_count',Vision,'num_heads');
 CopyField(aProjector,Prefix+'embedding_length',Vision,'hidden_size');
 CopyField(aProjector,Prefix+'feed_forward_length',Vision,'intermediate_size');
 CopyField(aProjector,Prefix+'projection_dim',Vision,'out_hidden_size');
 CopyField(aProjector,Prefix+'patch_size',Vision,'patch_size');
 CopyField(aProjector,Prefix+'spatial_merge_size',Vision,'spatial_merge_size');
 Vision.Add('temporal_patch_size',TPasJSONItemNumber.Create(2));
 Vision.Add('in_channels',TPasJSONItemNumber.Create(3));

 // The learned 2D position table describes the unmerged patch grid.
 ImageSize:=aProjector.GetInteger(Prefix+'image_size');
 Patch:=aProjector.GetInteger(Prefix+'patch_size');
 if (Patch<=0) or (ImageSize<Patch) or ((ImageSize mod Patch)<>0) or ((ImageSize div Patch)>46340) then begin
  raise EReadError.Create('Invalid Qwen projector position grid');
 end;
 Vision.Add('num_position_embeddings',IntegerItem(sqr(ImageSize div Patch)));

 CopyField(aProjector,Prefix+'image_mean',Processor,'image_mean');
 CopyField(aProjector,Prefix+'image_std',Processor,'image_std');
 CopyField(aProjector,Prefix+'image_min_pixels',Processor,'min_pixels');
 CopyField(aProjector,Prefix+'image_max_pixels',Processor,'max_pixels');

end;

procedure QwenGGUFConfig(const aGGUF,aProjector:TPasLLMGGUF;const aRoot,aText:TPasJSONItemObject);
var Prefix,Key:string;
    Width,Rotary,Inner,ValueHeads,Layers,Compression,Ratio:TPasLLMInt64;
    Index:TPasLLMSizeInt;
    Sections,Ratios,PLE:TPasLLMGGUFValue;
    Rope:TPasJSONItemObject;
    Items:TPasJSONItemArray;

 procedure TextField(const aKey,aField:string);
 begin
  CopyField(aGGUF,Prefix+aKey,aText,aField);
 end;

begin

 Prefix:=aGGUF.GetString('general.architecture')+'.';
 TextField('nextn_predict_layers','mtp_num_hidden_layers');
 TextField('ssm.conv_kernel','linear_conv_kernel_dim');
 TextField('ssm.state_size','linear_key_head_dim');
 TextField('ssm.group_count','linear_num_key_heads');
 TextField('ssm.time_step_rank','linear_num_value_heads');
 TextField('full_attention_interval','full_attention_interval');

 ValueHeads:=aGGUF.GetInteger(Prefix+'ssm.time_step_rank');
 Inner:=aGGUF.GetInteger(Prefix+'ssm.inner_size');
 if (ValueHeads<=0) or (Inner<ValueHeads) or ((Inner mod ValueHeads)<>0) then begin
  raise EReadError.Create('Invalid Qwen DeltaNet value dimensions');
 end;
 aText.Add('linear_value_head_dim',IntegerItem(Inner div ValueHeads));

 Rope:=TPasJSONItemObject.Create;
 aText.Add('rope_parameters',Rope);
 CopyField(aGGUF,Prefix+'rope.freq_base',Rope,'rope_theta');
 Width:=TPasJSON.GetInt64(aText.Properties['head_dim']);
 Rotary:=aGGUF.GetInteger(Prefix+'rope.dimension_count');
 if (Width>0) and (Rotary>0) then begin
  Rope.Add('partial_rotary_factor',TPasJSONItemNumber.Create(Rotary/Width));
 end;
 Sections:=aGGUF.FindValue(Prefix+'rope.dimension_sections');
 if assigned(Sections) then begin
  if (Sections.ValueType<>TPasLLMGGUFValueType.Arr) or (Sections.Count<3) then begin
   raise EReadError.Create('Incomplete Qwen multimodal rotary sections');
  end;
  Items:=TPasJSONItemArray.Create;
  Rope.Add('mrope_section',Items);
  for Index:=0 to 2 do begin
   Items.Add(IntegerItem(Sections.IntegerItems[Index]));
  end;
 end;

 if (Prefix='qwen4exp.') or (Prefix='qwen35moe.') then begin
  TextField('expert_count','num_experts');
  TextField('expert_used_count','num_experts_per_tok');
  TextField('expert_feed_forward_length','moe_intermediate_size');
  TextField('expert_shared_feed_forward_length','shared_expert_intermediate_size');
 end;

 if Prefix='qwen4exp.' then begin

  // Keep the exact n-gram hash constants along with the original converter metadata.
  for Index:=0 to aGGUF.KeyCount-1 do begin
   Key:=aGGUF.Keys[Index];
   if Copy(Key,1,length(Prefix))=Prefix then begin
    aText.Add(Key,MetadataItem(aGGUF.Values[Index]));
   end;
  end;

  TextField('hyper_connection.count','hc_count');
  TextField('hyper_connection.low_rank','hc_lowrank');
  TextField('attention.indexer.head_count','indexer_n_heads');
  TextField('attention.indexer.key_length','indexer_head_dim');
  TextField('attention.indexer.top_k','indexer_budget');
  // The qwen4exp GGUF family uses the sigmoid output gate in its recurrent layers.
  aText.Add('output_gate_type',TPasJSONItemString.Create('sigmoid'));
  TextField('ple.ngram_size','ngram_size');
  TextField('ple.heads_per_ngram','heads_per_ngram');
  TextField('ple.conv_kernel','ple_conv_kernel_size');
  TextField('ple.eos_token_id','eos_token_id');
  CopyField(aGGUF,Prefix+'ple.image_token_id',aRoot,'image_token_id');

  // GGUF compression zero selects a recurrent layer. The optional MTP suffix is outside the decoder.
  Layers:=TPasJSON.GetInt64(aText.Properties['num_hidden_layers']);
  Ratios:=aGGUF.FindValue(Prefix+'attention.compress_ratios');
  if assigned(Ratios) then begin
   if (Ratios.ValueType<>TPasLLMGGUFValueType.Arr) or (Ratios.Count<Layers) then begin
    raise EReadError.Create('Incomplete Qwen sparse attention configuration');
   end;
   Items:=TPasJSONItemArray.Create;
   aText.Add('layer_types',Items);
   Compression:=0;
   for Index:=0 to Layers-1 do begin
    Ratio:=Ratios.IntegerItems[Index];
    if Ratio=0 then begin
     Items.Add(TPasJSONItemString.Create('linear_attention'));
    end else begin
     if (Ratio<1) or ((Compression<>0) and (Compression<>Ratio)) then begin
      raise EReadError.Create('Incompatible Flash-Next attention compression');
     end;
     Compression:=Ratio;
     Items.Add(TPasJSONItemString.Create('full_attention'));
    end;
   end;
   if Compression>0 then begin
    aText.Add('indexer_compress_ratio',IntegerItem(Compression));
   end;

   // The appended prediction layer can compress a different number of rows than the trunk.
   if (aGGUF.GetInteger(Prefix+'nextn_predict_layers')=1) and (Ratios.Count>Layers) then begin
    aText.Add('mtp_indexer_compress_ratio',IntegerItem(Ratios.IntegerItems[Layers]));
   end;
  end;

  PLE:=aGGUF.FindValue(Prefix+'ple.layers');
  if assigned(PLE) then begin
   Items:=TPasJSONItemArray.Create;
   aText.Add('ple_layer_ids',Items);
   for Index:=0 to PLE.Count-1 do begin
    Items.Add(IntegerItem(PLE.IntegerItems[Index]+1));
   end;
  end;

 end;

 if assigned(aProjector) then begin
  VisionConfig(aProjector,aRoot);
 end;

end;

end.
