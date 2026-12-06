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
unit PasLLM.Arch.StableDiffusion.Original;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.SafeTensors;

type TPasLLMOriginalTensor=record
      Tensor:TPasLLMSafeTensorsTensor;
      QKVPart:TPasLLMInt32;
      Transpose:boolean;
     end;

     { TPasLLMStableDiffusionOriginal }
     TPasLLMStableDiffusionOriginal=class
      private
       fWeights:TPasLLMSafeTensorsCheckpoint;
       fComponent,fPrefix:string;
       fLayers:TPasLLMInt32;
       fOpenCLIP:boolean;
      public
       constructor Create(const aWeights:TPasLLMSafeTensorsCheckpoint;const aComponent:string;const aLayers:TPasLLMInt32);
       function Resolve(const aName:string):TPasLLMOriginalTensor;
     end;

function PasLLMOriginalUNetName(const aName:string;const aLayers:TPasLLMInt32;
                               const aWeights:TPasLLMSafeTensorsCheckpoint=nil):string;

implementation

uses SysUtils;

function Part(var aPath:string):string;
var Dot:TPasLLMInt32;
begin

 Dot:=pos('.',aPath);
 if Dot=0 then begin
  result:=aPath;
  aPath:='';
 end else begin
  result:=copy(aPath,1,Dot-1);
  Delete(aPath,1,Dot);
 end;

end;

function ResNet(const aPath:string):string;
var Tail,Layer:string;
begin

 Tail:=aPath;
 Layer:=Part(Tail);
 if Layer='norm1' then begin
  Layer:='in_layers.0';
 end else if Layer='conv1' then begin
  Layer:='in_layers.2';
 end else if Layer='norm2' then begin
  Layer:='out_layers.0';
 end else if Layer='conv2' then begin
  Layer:='out_layers.3';
 end else if Layer='time_emb_proj' then begin
  Layer:='emb_layers.1';
 end else if Layer='conv_shortcut' then begin
  Layer:='skip_connection';
 end;
 result:=Layer+'.'+Tail;

end;

function PasLLMOriginalUNetName(const aName:string;const aLayers:TPasLLMInt32;
                               const aWeights:TPasLLMSafeTensorsCheckpoint):string;
var Tail,Group,Kind,Prefix,Projection:string;
    Stage,Layer,Index:TPasLLMInt32;
begin

 Tail:=aName;
 Group:=Part(Tail);
 if (Group='time_embedding') or (Group='add_embedding') then begin
  if Group='time_embedding' then begin
   Prefix:='time_embed.';
  end else begin
   Prefix:='label_emb.0.';
  end;
  Projection:=Part(Tail);
  if Projection='linear_1' then begin
   Prefix:=Prefix+'0.';
  end else if Projection='linear_2' then begin
   Prefix:=Prefix+'2.';
  end else begin
   result:='';
   exit;
  end;
 end else if Group='conv_in' then begin
  Prefix:='input_blocks.0.0.';
 end else if Group='conv_norm_out' then begin
  Prefix:='out.0.';
 end else if Group='conv_out' then begin
  Prefix:='out.2.';
 end else if Group='class_embedding' then begin
  Prefix:='label_emb.';
 end else if Group='mid_block' then begin
  Kind:=Part(Tail);
  Layer:=StrToInt(Part(Tail));
  if Kind='resnets' then begin
   Prefix:='middle_block.'+IntToStr(Layer*2)+'.';
   Tail:=ResNet(Tail);
  end else if Kind='attentions' then begin
   Prefix:='middle_block.1.';
  end else begin
   result:='';
   exit;
  end;
 end else if (Group='up_blocks') or (Group='down_blocks') then begin
  Stage:=StrToInt(Part(Tail));
  Kind:=Part(Tail);
  Layer:=StrToInt(Part(Tail));
  Index:=(Stage*(aLayers+1))+Layer;
  if Group='down_blocks' then begin
   Prefix:='input_blocks.'+IntToStr(Index+1);
  end else begin
   Prefix:='output_blocks.'+IntToStr(Index);
  end;

  if Kind='resnets' then begin
   Prefix:=Prefix+'.0.';
   Tail:=ResNet(Tail);
  end else if Kind='attentions' then begin
   Prefix:=Prefix+'.1.';
  end else if Kind='downsamplers' then begin
   Prefix:='input_blocks.'+IntToStr((Stage+1)*(aLayers+1))+'.0.op.';
   Part(Tail);
  end else if Kind='upsamplers' then begin
   Prefix:='output_blocks.'+IntToStr(((Stage+1)*(aLayers+1))-1);
   if assigned(aWeights) and assigned(aWeights.Find('model.diffusion_model.'+Prefix+'.1.'+Tail)) then begin
    Prefix:=Prefix+'.1.';
   end else begin
    Prefix:=Prefix+'.2.';
   end;
  end else begin
   result:='';
   exit;
  end;
 end else begin
  result:='';
  exit;
 end;
 result:=Prefix+Tail;

end;

function OriginalMMDiTName(const aName:string;const aControl:boolean;out aQKVPart:TPasLLMInt32):string;
const Projections:array[0..22,0..1] of string=
       (
        ('pos_embed.proj','x_embedder.proj'),
        ('context_embedder','context_embedder'),
        ('time_text_embed.timestep_embedder.linear_1','t_embedder.mlp.0'),
        ('time_text_embed.timestep_embedder.linear_2','t_embedder.mlp.2'),
        ('time_text_embed.text_embedder.linear_1','y_embedder.mlp.0'),
        ('time_text_embed.text_embedder.linear_2','y_embedder.mlp.2'),
        ('norm_out.linear','final_layer.adaLN_modulation.1'),
        ('proj_out','final_layer.linear'),
        ('norm1.linear','x_block.adaLN_modulation.1'),
        ('norm1_context.linear','context_block.adaLN_modulation.1'),
        ('ff.net.0.proj','x_block.mlp.fc1'),
        ('ff.net.2','x_block.mlp.fc2'),
        ('ff_context.net.0.proj','context_block.mlp.fc1'),
        ('ff_context.net.2','context_block.mlp.fc2'),
        ('attn.to_out.0','x_block.attn.proj'),
        ('attn.to_add_out','context_block.attn.proj'),
        ('attn.norm_q','x_block.attn.ln_q'),
        ('attn.norm_k','x_block.attn.ln_k'),
        ('attn.norm_added_q','context_block.attn.ln_q'),
        ('attn.norm_added_k','context_block.attn.ln_k'),
        ('attn2.to_out.0','x_block.attn2.proj'),
        ('attn2.norm_q','x_block.attn2.ln_q'),
        ('attn2.norm_k','x_block.attn2.ln_k')
       );
      QKVProjections:array[0..2,0..3] of string=
       (
        ('attn.to_q','attn.to_k','attn.to_v','x_block.attn.qkv'),
        ('attn.add_q_proj','attn.add_k_proj','attn.add_v_proj','context_block.attn.qkv'),
        ('attn2.to_q','attn2.to_k','attn2.to_v','x_block.attn2.qkv')
       );
var Name,Prefix,Suffix:string;
    Dot,Index,Slot:TPasLLMInt32;

 function ProjectionName(const aProjection:string):string;
 begin
  if aControl then begin
   // The image-only ControlNet stores each projection directly inside its transformer block.
   if pos('x_block.',aProjection)<>1 then begin
    result:='';
    exit;
   end;
   result:=Prefix+copy(aProjection,length('x_block.')+1,MaxInt)+Suffix;
  end else begin
   result:=Prefix+aProjection+Suffix;
  end;
 end;

begin

 aQKVPart:=-1;
 if aControl and (pos('transformer_blocks.',aName)<>1) then begin
  result:=aName;
  exit;
 end;
 if aName='pos_embed.pos_embed' then begin
  result:='pos_embed';
  exit;
 end;

 Name:=aName;
 Prefix:='';
 if pos('transformer_blocks.',Name)=1 then begin
  Part(Name);
  if aControl then begin
   Prefix:='transformer_blocks.'+Part(Name)+'.';
  end else begin
   Prefix:='joint_blocks.'+Part(Name)+'.';
  end;
 end;

 Dot:=LastDelimiter('.',Name);
 if Dot=0 then begin
  result:='';
  exit;
 end;
 Suffix:=copy(Name,Dot,MaxInt);
 SetLength(Name,Dot-1);

 for Index:=low(Projections) to high(Projections) do begin
  if Name=Projections[Index,0] then begin
   result:=ProjectionName(Projections[Index,1]);
   exit;
  end;
 end;

 for Index:=low(QKVProjections) to high(QKVProjections) do begin
  for Slot:=0 to 2 do begin
   if Name=QKVProjections[Index,Slot] then begin
    aQKVPart:=Slot;
    result:=ProjectionName(QKVProjections[Index,3]);
    exit;
   end;
  end;
 end;

 result:='';

end;

constructor TPasLLMStableDiffusionOriginal.Create(const aWeights:TPasLLMSafeTensorsCheckpoint;const aComponent:string;const aLayers:TPasLLMInt32);
var Required:string;

 function HasPrefix(const aPrefix:string;const aToken:string):boolean;
 begin
  result:=assigned(aWeights.Find(aPrefix+aToken));
 end;

begin

 inherited Create;

 fWeights:=aWeights;
 fComponent:=aComponent;
 fLayers:=aLayers;
 if aComponent='unet' then begin
  fPrefix:='model.diffusion_model.';
  Required:='input_blocks.0.0.weight';
 end else if aComponent='transformer' then begin
  fPrefix:='model.diffusion_model.';
  Required:='x_embedder.proj.weight';
 end else if aComponent='controlnet' then begin
  Required:='transformer_blocks.0.attn.qkv.weight';
 end else if aComponent='sd3_clip_l' then begin
  fPrefix:='text_encoders.clip_l.transformer.';
  Required:='text_model.embeddings.token_embedding.weight';
 end else if aComponent='sd3_clip_g' then begin
  fPrefix:='text_encoders.clip_g.transformer.';
  Required:='text_model.embeddings.token_embedding.weight';
 end else if aComponent='sd3_t5' then begin
  fPrefix:='text_encoders.t5xxl.transformer.';
  Required:='shared.weight';
 end else if aComponent='vae' then begin
  fPrefix:='first_stage_model.';
  Required:='decoder.conv_in.weight';
 end else if (aComponent='text_encoder') or (aComponent='text_encoder_2') then begin
  // SD1 and SDXL-L store Hugging Face CLIP names. SD2 and SDXL-G use fused OpenCLIP QKV.
  Required:='text_model.embeddings.token_embedding.weight';
  if (aComponent='text_encoder') and HasPrefix('cond_stage_model.transformer.',Required) then begin
   fPrefix:='cond_stage_model.transformer.';
  end else if (aComponent='text_encoder') and HasPrefix('conditioner.embedders.0.transformer.',Required) then begin
   fPrefix:='conditioner.embedders.0.transformer.';
  end else begin
   fOpenCLIP:=true;
   Required:='token_embedding.weight';
   if aComponent='text_encoder' then begin
    fPrefix:='cond_stage_model.model.';
   end else if HasPrefix('conditioner.embedders.1.model.',Required) then begin
    fPrefix:='conditioner.embedders.1.model.';
   end else begin
    fPrefix:='conditioner.embedders.0.model.';
   end;
  end;
 end else begin
  raise EArgumentException.Create('Unknown original Stable Diffusion component '+aComponent);
 end;

 if not HasPrefix(fPrefix,Required) then begin
  raise EConvertError.Create('Original checkpoint lacks '+aComponent+' tensor '+fPrefix+Required);
 end;
 if (aComponent='text_encoder_2') and (not HasPrefix(fPrefix,'text_projection')) then begin
  raise EConvertError.Create('Original checkpoint lacks '+aComponent+' tensor '+fPrefix+'text_projection');
 end;

end;

function TPasLLMStableDiffusionOriginal.Resolve(const aName:string):TPasLLMOriginalTensor;
var Name,Layer,PartName,Suffix:string;
begin

 result:=Default(TPasLLMOriginalTensor);
 result.QKVPart:=-1;
 Name:=aName;
 if fComponent='unet' then begin
  Name:=PasLLMOriginalUNetName(aName,fLayers,fWeights);
 end else if (fComponent='transformer') or (fComponent='controlnet') then begin
  Name:=OriginalMMDiTName(aName,fComponent='controlnet',result.QKVPart);
 end else if fComponent='vae' then begin
  if pos('decoder.post_quant_conv.',Name)=1 then begin
   Delete(Name,1,length('decoder.'));
  end else if pos('encoder.quant_conv.',Name)=1 then begin
   Delete(Name,1,length('encoder.'));
  end;
 end else if fOpenCLIP then begin
  if aName='text_model.embeddings.token_embedding.weight' then begin
   Name:='token_embedding.weight';
  end else if aName='text_model.embeddings.position_embedding.weight' then begin
   Name:='positional_embedding';
  end else if pos('text_model.final_layer_norm.',Name)=1 then begin
   Name:='ln_final.'+copy(Name,length('text_model.final_layer_norm.')+1,MaxInt);
  end else if aName='text_projection.weight' then begin
   if fComponent='text_encoder' then begin
    exit;
   end;
   Name:='text_projection';
   result.Transpose:=true;
  end else if pos('text_model.encoder.layers.',Name)=1 then begin
   Delete(Name,1,length('text_model.encoder.layers.'));
   Layer:=Part(Name);
   PartName:=Part(Name);
   if PartName='self_attn' then begin
    PartName:=Part(Name);
    if PartName='out_proj' then begin
     Suffix:='attn.out_proj.'+Name;
    end else begin
     if PartName='q_proj' then begin
      result.QKVPart:=0;
     end else if PartName='k_proj' then begin
      result.QKVPart:=1;
     end else if PartName='v_proj' then begin
      result.QKVPart:=2;
     end else begin
      exit;
     end;
     Suffix:='attn.in_proj_'+Name;
    end;
   end else if PartName='layer_norm1' then begin
    Suffix:='ln_1.'+Name;
   end else if PartName='layer_norm2' then begin
    Suffix:='ln_2.'+Name;
   end else if PartName='mlp' then begin
    PartName:=Part(Name);
    if PartName='fc1' then begin
     Suffix:='mlp.c_fc.'+Name;
    end else if PartName='fc2' then begin
     Suffix:='mlp.c_proj.'+Name;
    end else begin
     exit;
    end;
   end else begin
    exit;
   end;
   Name:='transformer.resblocks.'+Layer+'.'+Suffix;
  end else begin
   exit;
  end;
 end;

 if Name<>'' then begin
  result.Tensor:=fWeights.Find(fPrefix+Name);
 end;

end;

end.
