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
unit PasLLM.Loader.QwenLayout;
{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Types,PasLLM.Loader.LanguageTypes;

function QwenLayout(const aName:string;const aConfig:TPasJSONItemObject;const aFind:TPasLLMFindGGUFTensor):TPasLLMGGUFLayout;
procedure QwenHeadSpan(const aLayout:TPasLLMGGUFLayout;const aOffset:TPasLLMInt64;out aPhysical,aSpan:TPasLLMInt64);
function QwenSlice(const aLayout:TPasLLMGGUFLayout;const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Math,PasLLM.SafeTensors,PasLLM.Loader.GGUF;

function Direct(const aTensor:TPasLLMGGUFTensor):TPasLLMGGUFLayout;
var Index:TPasLLMInt32;
begin

 result:=Default(TPasLLMGGUFLayout);
 result.Tensor:=aTensor;
 if assigned(aTensor) then begin
  SetLength(result.Dims,aTensor.CountDimensions);
  for Index:=0 to length(result.Dims)-1 do begin
   result.Dims[Index]:=aTensor.Dimensions[length(result.Dims)-(Index+1)];
  end;
 end;

end;

// Split the layer index without interpreting any following numeric component as a layer.
function LayerName(const aName,aPrefix:string;out aBlock:TPasLLMInt32;out aTail:string):boolean;
var First,Last:TPasLLMInt32;
begin

 result:=false;
 if copy(aName,1,length(aPrefix))<>aPrefix then begin
  exit;
 end;
 First:=length(aPrefix)+1;
 Last:=First;
 while (Last<=length(aName)) and CharInSet(aName[Last],['0'..'9']) do begin
  inc(Last);
 end;

 if ((Last<=First) or (Last>=length(aName))) or (aName[Last]<>'.') then begin
  exit;
 end;
 if not TryStrToInt(copy(aName,First,Last-First),aBlock) then begin
  exit;
 end;
 aTail:=copy(aName,Last+1,MaxInt);
 result:=true;

end;

function Visual(const aName:string;const aFind:TPasLLMFindGGUFTensor):TPasLLMGGUFLayout;
var Name,Suffix,Tail,Block:string;
    Index,Dot:TPasLLMInt32;
    Channels,Patch:TPasLLMInt64;
begin

 result:=Default(TPasLLMGGUFLayout);
 Name:=copy(aName,length('model.visual.')+1,MaxInt);
 Dot:=LastDelimiter('.',Name);
 Suffix:=copy(Name,Dot,MaxInt);
 Name:=copy(Name,1,Dot-1);

 if Name='patch_embed.proj' then begin
  result:=Direct(aFind('v.patch_embd'+Suffix));
  if assigned(result.Tensor) and (Suffix='.weight') then begin

   result.Second:=aFind('v.patch_embd.weight.1');
   if ((not assigned(result.Second)) or (length(result.Dims)<>4)) or
      (result.Tensor.CountElements<>result.Second.CountElements) then begin
    raise EConvertError.Create('Incomplete Qwen GGUF temporal patch embedding');
   end;
   for Index:=0 to 3 do begin
    if result.Tensor.Dimensions[Index]<>result.Second.Dimensions[Index] then begin
     raise EConvertError.Create('Mismatched Qwen GGUF temporal patch filter shapes');
    end;
   end;
   Channels:=result.Dims[1];
   Patch:=result.Dims[2];
   if (Channels<>3) or (result.Dims[3]<>Patch) then begin
    raise EConvertError.Create('Invalid Qwen GGUF RGB patch filters');
   end;
   SetLength(result.Dims,5);
   result.Dims[2]:=2;
   result.Dims[3]:=Patch;
   result.Dims[4]:=Patch;
   result.Order:=TPasLLMGGUFOrder.PatchFrames;

  end;
 end else if Name='pos_embed' then begin
  result:=Direct(aFind('v.position_embd'+Suffix));
 end else if Name='merger.norm' then begin
  result:=Direct(aFind('v.post_ln'+Suffix));
 end else if Name='merger.linear_fc1' then begin
  result:=Direct(aFind('mm.0'+Suffix));
 end else if Name='merger.linear_fc2' then begin
  result:=Direct(aFind('mm.2'+Suffix));
 end else if LayerName(Name,'blocks.',Index,Tail) then begin

  Block:=('v.blk.'+IntToStr(Index))+'.';
  if Tail='attn.qkv' then begin
   Name:='attn_qkv';
  end else if Tail='attn.proj' then begin
   Name:='attn_out';
  end else if Tail='mlp.linear_fc1' then begin
   Name:='ffn_up';
  end else if Tail='mlp.linear_fc2' then begin
   Name:='ffn_down';
  end else if Tail='norm1' then begin
   Name:='ln1';
  end else if Tail='norm2' then begin
   Name:='ln2';
  end else begin
   exit;
  end;
  result:=Direct(aFind((Block+Name)+Suffix));

 end;

end;

function QwenLayout(const aName:string;const aConfig:TPasJSONItemObject;const aFind:TPasLLMFindGGUFTensor):TPasLLMGGUFLayout;
var Tail,Block,Name,Fused:string;
    Config:TPasJSONItemObject;
    Index,KeyHeads,ValueHeads,KeyWidth,ValueWidth,Width,Kernel:TPasLLMInt32;
    KeyCount,ValueCount,SplitRows,Rows,Step,Prefix,Period:TPasLLMInt64;
    Transform:TPasLLMGGUFTransform;
    Conv:boolean;
begin

 result:=Default(TPasLLMGGUFLayout);
 if copy(aName,1,length('model.visual.'))='model.visual.' then begin
  result:=Visual(aName,aFind);
  exit;
 end;

 if (aName='model.language_model.embed_tokens.weight') or (aName='model.embed_tokens.weight') then begin
  result:=Direct(aFind('token_embd.weight'));
  exit;
 end;
 if aName='lm_head.weight' then begin
  result:=Direct(aFind('output.weight'));
  exit;
 end;
 if (aName='model.language_model.norm.weight') or (aName='model.norm.weight') then begin
  result:=Direct(aFind('output_norm.weight'));
  result.Transform:=TPasLLMGGUFTransform.CenteredNorm;
  exit;
 end;

 // NextN appends its transformer after the trunk in GGUF and starts its own layer numbering in HF.
 if copy(aName,1,4)='mtp.' then begin

  Config:=aConfig.Properties['text_config'] as TPasJSONItemObject;
  if not assigned(Config) then begin
   Config:=aConfig;
  end;
  if TPasJSON.GetInt64(Config.Properties['mtp_num_hidden_layers'],0)<>1 then begin
   exit;
  end;

  if LayerName(aName,'mtp.layers.',Index,Tail) then begin
   if Index<>0 then begin
    exit;
   end;
   Index:=TPasJSON.GetInt64(Config.Properties['num_hidden_layers']);
  end else begin

   Block:='blk.'+IntToStr(TPasJSON.GetInt64(Config.Properties['num_hidden_layers']))+'.nextn.';
   Transform:=TPasLLMGGUFTransform.Identity;
   if aName='mtp.fc.weight' then begin
    Name:='eh_proj.weight';
   end else if aName='mtp.embed_tokens.weight' then begin
    Name:='embed_tokens.weight';
   end else if aName='mtp.lm_head.weight' then begin
    Name:='shared_head_head.weight';
   end else begin
    Transform:=TPasLLMGGUFTransform.CenteredNorm;
    if aName='mtp.pre_fc_norm_embedding.weight' then begin
     Name:='enorm.weight';
    end else if aName='mtp.pre_fc_norm_hidden.weight' then begin
     Name:='hnorm.weight';
    end else if aName='mtp.norm.weight' then begin
     Name:='shared_head_norm.weight';
    end else begin
     exit;
    end;
   end;

   result:=Direct(aFind(Block+Name));
   result.Transform:=Transform;
   exit;

  end;

 end else if (not LayerName(aName,'model.language_model.layers.',Index,Tail)) and
             (not LayerName(aName,'model.layers.',Index,Tail)) then begin
  exit;
 end;
 Block:=('blk.'+IntToStr(Index))+'.';
 Transform:=TPasLLMGGUFTransform.Identity;

 // Dense attention and feed-forward projections preserve the row ordering of the checkpoint.
 if Tail='input_layernorm.weight' then begin
  Name:='attn_norm.weight';
  Transform:=TPasLLMGGUFTransform.CenteredNorm;
 end else if Tail='post_attention_layernorm.weight' then begin
  Name:='post_attention_norm.weight';
  Transform:=TPasLLMGGUFTransform.CenteredNorm;
 end else if Tail='mlp.gate_proj.weight' then begin
  Name:='ffn_gate.weight';
 end else if Tail='mlp.up_proj.weight' then begin
  Name:='ffn_up.weight';
 end else if Tail='mlp.down_proj.weight' then begin
  Name:='ffn_down.weight';
 end else if Tail='self_attn.q_proj.weight' then begin
  Name:='attn_q.weight';
 end else if Tail='self_attn.k_proj.weight' then begin
  Name:='attn_k.weight';
 end else if Tail='self_attn.v_proj.weight' then begin
  Name:='attn_v.weight';
 end else if Tail='self_attn.o_proj.weight' then begin
  Name:='attn_output.weight';
 end else if Tail='self_attn.q_norm.weight' then begin
  Name:='attn_q_norm.weight';
  Transform:=TPasLLMGGUFTransform.CenteredNorm;
 end else if Tail='self_attn.k_norm.weight' then begin
  Name:='attn_k_norm.weight';
  Transform:=TPasLLMGGUFTransform.CenteredNorm;
 end else begin
  Name:='';
 end;

 if Name<>'' then begin
  result:=Direct(aFind(Block+Name));
  result.Transform:=Transform;
  exit;
 end;
 if copy(Tail,1,length('linear_attn.'))<>'linear_attn.' then begin
  exit;
 end;

 // Physical GGUF heads cycle through key heads first. HF groups all their value heads together.
 Config:=aConfig.Properties['text_config'] as TPasJSONItemObject;
 if not assigned(Config) then begin
  Config:=aConfig;
 end;
 KeyHeads:=TPasJSON.GetInt64(Config.Properties['linear_num_key_heads']);
 ValueHeads:=TPasJSON.GetInt64(Config.Properties['linear_num_value_heads']);
 KeyWidth:=TPasJSON.GetInt64(Config.Properties['linear_key_head_dim']);
 ValueWidth:=TPasJSON.GetInt64(Config.Properties['linear_value_head_dim']);
 Width:=TPasJSON.GetInt64(Config.Properties['hidden_size']);
 Kernel:=TPasJSON.GetInt64(Config.Properties['linear_conv_kernel_dim']);
 if ((min(min(KeyHeads,ValueHeads),min(KeyWidth,ValueWidth))<=0) or (min(Width,Kernel)<=0)) or
    ((ValueHeads mod KeyHeads)<>0) then begin
  raise EConvertError.Create('Missing GGUF dimensions for Qwen linear attention');
 end;

 KeyCount:=TPasLLMInt64(KeyHeads)*KeyWidth;
 ValueCount:=TPasLLMInt64(ValueHeads)*ValueWidth;
 SplitRows:=0;
 Rows:=0;
 Step:=0;
 Prefix:=0;
 Period:=0;
 Fused:='';
 Conv:=false;
 Tail:=copy(Tail,length('linear_attn.')+1,MaxInt);
 if Tail='in_proj_qkv.weight' then begin
  Name:='attn_qkv.weight';
  Fused:='attn_qkv_gate.weight';
  Rows:=(2*KeyCount)+ValueCount;
  Step:=TPasLLMInt64(ValueWidth)*Width;
  Prefix:=(2*KeyCount)*Width;
 end else if Tail='in_proj_z.weight' then begin
  Name:='attn_gate.weight';
  Fused:='attn_qkv_gate.weight';
  Rows:=ValueCount;
  SplitRows:=(2*KeyCount)+ValueCount;
  Step:=TPasLLMInt64(ValueWidth)*Width;
 end else if Tail='in_proj_b.weight' then begin
  Name:='ssm_beta.weight';
  Fused:='ssm_beta_alpha.weight';
  Rows:=ValueHeads;
  Step:=Width;
 end else if Tail='in_proj_a.weight' then begin
  Name:='ssm_alpha.weight';
  Fused:='ssm_beta_alpha.weight';
  Rows:=ValueHeads;
  SplitRows:=ValueHeads;
  Step:=Width;
 end else if Tail='conv1d.weight' then begin
  Name:='ssm_conv1d.weight';
  Step:=TPasLLMInt64(ValueWidth)*Kernel;
  Prefix:=(2*KeyCount)*Kernel;
  Conv:=true;
 end else if Tail='A_log' then begin
  Name:='ssm_a';
  Step:=1;
  Transform:=TPasLLMGGUFTransform.LogDecay;
 end else if Tail='dt_bias' then begin
  Name:='ssm_dt.bias';
  Step:=1;
 end else if Tail='norm.weight' then begin
  Name:='ssm_norm.weight';
 end else if Tail='out_proj.weight' then begin
  Name:='ssm_out.weight';
  Step:=ValueWidth;
 end else begin
  exit;
 end;

 result:=Direct(aFind(Block+Name));
 if (not assigned(result.Tensor)) and (Fused<>'') then begin
  result:=Direct(aFind(Block+Fused));
  if assigned(result.Tensor) then begin
   if ((length(result.Dims)<>2) or (result.Dims[1]<>Width)) or ((SplitRows+Rows)>result.Dims[0]) then begin
    raise EConvertError.Create('Invalid fused Qwen GGUF tensor '+Fused);
   end;
   result.Base:=SplitRows*Width;
   result.Dims[0]:=Rows;
  end;
 end;
 if not assigned(result.Tensor) then begin
  exit;
 end;

 if Conv then begin
  if ((length(result.Dims)<>2) or (result.Dims[0]<>((2*KeyCount)+ValueCount))) or (result.Dims[1]<>Kernel) then begin
   raise EConvertError.Create('Invalid Qwen GGUF depthwise convolution dimensions');
  end;
  SetLength(result.Dims,3);
  result.Dims[1]:=1;
  result.Dims[2]:=Kernel;
 end;

 result.Transform:=Transform;
 if (Step>0) and (ValueHeads<>KeyHeads) then begin
  Period:=Prefix+(Step*ValueHeads);
  result.Order:=TPasLLMGGUFOrder.ValueHeads;
  result.KeyHeads:=KeyHeads;
  result.ValueHeads:=ValueHeads;
  result.HeadSpan:=Step;
  result.PrefixSpan:=Prefix;
  result.Period:=Period;
 end;

end;

// Return the first physical element and the contiguous span after it for one logical offset.
procedure QwenHeadSpan(const aLayout:TPasLLMGGUFLayout;const aOffset:TPasLLMInt64;out aPhysical,aSpan:TPasLLMInt64);
var Within,Local,Head,Ratio:TPasLLMInt64;
begin

 Within:=aOffset mod aLayout.Period;
 if Within<aLayout.PrefixSpan then begin
  aPhysical:=aOffset;
  aSpan:=aLayout.PrefixSpan-Within;
 end else begin
  Local:=Within-aLayout.PrefixSpan;
  Head:=Local div aLayout.HeadSpan;
  Ratio:=aLayout.ValueHeads div aLayout.KeyHeads;
  aSpan:=aLayout.HeadSpan-(Local mod aLayout.HeadSpan);
  aPhysical:=(((aOffset-Within)+aLayout.PrefixSpan)+
             ((((Head mod Ratio)*aLayout.KeyHeads)+(Head div Ratio))*aLayout.HeadSpan))+(Local mod aLayout.HeadSpan);
 end;

end;

function QwenSlice(const aLayout:TPasLLMGGUFLayout;const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray;
var Index:TPasLLMSizeInt;
    Elements,Done,Offset,Span,Physical,Plane,Group,Window,Last:TPasLLMInt64;
    Part,Other:TPasLLMFloatDynamicArray;
    Value:PPasLLMFloat;
begin

 result:=nil;
 Part:=nil;
 if not assigned(aLayout.Tensor) then begin
  raise EConvertError.Create('Missing Qwen GGUF tensor');
 end;
 Elements:=1;
 for Index:=0 to length(aLayout.Dims)-1 do begin
  if (aLayout.Dims[Index]<1) or (Elements>(High(TPasLLMInt64) div aLayout.Dims[Index])) then begin
   raise ERangeError.Create('Invalid GGUF tensor dimensions');
  end;
  Elements:=Elements*aLayout.Dims[Index];
 end;
 if ((aFirst<0) or (aCount<0)) or ((aFirst>Elements) or (aCount>(Elements-aFirst))) then begin
  raise ERangeError.Create('GGUF tensor slice outside logical dimensions');
 end;
 if aCount=0 then begin
  exit;
 end;
 if aCount>(High(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)) then begin
  raise ERangeError.Create('GGUF tensor slice exceeds addressable memory');
 end;

 case aLayout.Order of
  TPasLLMGGUFOrder.Plain:begin
   result:=aLayout.Tensor.ReadAsFloats(aLayout.Base+aFirst,aCount);
  end;
  TPasLLMGGUFOrder.PatchFrames:begin

   // The two physical temporal filters interleave along the HF time axis of every output-channel pair.
   Plane:=aLayout.Dims[3]*aLayout.Dims[4];
   Group:=aFirst div (2*Plane);
   Window:=Group*Plane;
   Last:=(((aFirst+aCount)-1) div (2*Plane))+1;
   Span:=(Last-Group)*Plane;
   Part:=aLayout.Tensor.ReadAsFloats(Window,Span);
   Other:=aLayout.Second.ReadAsFloats(Window,Span);
   SetLength(result,aCount);
   Done:=0;
   while Done<aCount do begin
    Offset:=aFirst+Done;
    Physical:=((Offset div (2*Plane))*Plane)+(Offset mod Plane);
    Span:=min(aCount-Done,Plane-(Offset mod Plane));
    if ((Offset div Plane) and 1)=0 then begin
     Move(Part[Physical-Window],result[Done],Span*SizeOf(TPasLLMFloat));
    end else begin
     Move(Other[Physical-Window],result[Done],Span*SizeOf(TPasLLMFloat));
    end;
    inc(Done,Span);
   end;

  end;
  TPasLLMGGUFOrder.ValueHeads:begin

   // Read small repeating column permutations as one contiguous window, including partial end rows.
   if aLayout.Period<=1048576 then begin
    Window:=(aFirst div aLayout.Period)*aLayout.Period;
    Last:=((((aFirst+aCount)-1) div aLayout.Period)+1)*aLayout.Period;
    Part:=aLayout.Tensor.ReadAsFloats(aLayout.Base+Window,Last-Window);
   end else begin
    Window:=0;
   end;

   SetLength(result,aCount);
   Done:=0;
   while Done<aCount do begin
    QwenHeadSpan(aLayout,aFirst+Done,Physical,Span);
    Span:=min(Span,aCount-Done);
    if aLayout.Period<=1048576 then begin
     Move(Part[Physical-Window],result[Done],Span*SizeOf(TPasLLMFloat));
    end else begin
     Part:=aLayout.Tensor.ReadAsFloats(aLayout.Base+Physical,Span);
     Move(Part[0],result[Done],Span*SizeOf(TPasLLMFloat));
    end;
    inc(Done,Span);
   end;

  end;
  else begin
   raise EConvertError.Create('Unsupported GGUF tensor layout');
  end;
 end;

 case aLayout.Transform of
  TPasLLMGGUFTransform.CenteredNorm:begin
   for Index:=0 to length(result)-1 do begin
    Value:=@result[Index];
    Value^:=Value^-1.0;
   end;
  end;
  TPasLLMGGUFTransform.LogDecay:begin
   for Index:=0 to length(result)-1 do begin
    Value:=@result[Index];
    if Value^<0.0 then begin
     Value^:=ln(-Value^);
    end else if Value^=0.0 then begin
     Value^:=NegInfinity;
    end else begin
     raise EConvertError.Create('Invalid Qwen GGUF state decay');
    end;
   end;
  end;
  else begin
  end;
 end;

end;

end.
