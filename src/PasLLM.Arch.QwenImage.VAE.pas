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
unit PasLLM.Arch.QwenImage.VAE;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.QwenImage.Layers;

type TPasLLMQwenImageVAE=class(TPasLLMQwenImageComponent)
      private
       type TMap=record
             Values:TPasLLMFloatDynamicArray;
             Width:TPasLLMInt32;
             Height:TPasLLMInt32;
             Channels:TPasLLMInt32;
            end;
       var fChannels:TPasLLMInt32;
           fLatents:TPasLLMInt32;
           fStages:TPasLLMInt32;
           fScale:TPasLLMInt32;
           fBlocks:TPasLLMInt32;
           fPacking:TPasLLMInt32;
           fResidualStages:boolean;
           fTemporal:TPasLLMInt32DynamicArray;
           fMean:TPasLLMFloatDynamicArray;
           fStd:TPasLLMFloatDynamicArray;
       function Map(const aWidth,aHeight,aChannels:TPasLLMInt32):TMap;
       function Conv(const aInput:TMap;const aName:string;const aStride:TPasLLMInt32=1;const aUp:boolean=false):TMap;
       function Norm(const aInput:TMap;const aName:string;const aActivate:boolean):TMap;
       function Residual(const aInput:TMap;const aName:string):TMap;
       function Middle(const aInput:TMap;const aName:string):TMap;
       procedure AddDownShortcut(var aOutput:TMap;const aInput:TMap;const aSpace,aTime:TPasLLMInt32);
       procedure AddUpShortcut(var aOutput:TMap;const aInput:TMap;const aTime:TPasLLMInt32);
      public
       constructor Create(const aDirectory:string;const aOps:TPasLLMCondLayers);
       // Encode the posterior mode of one normalized HWC RGB(A) image into packed, standardized DiT latents.
       function Encode(const aPixels:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
       // Decode one grid of packed, standardized latents into HWC pixels in [-1,1].
       function Decode(const aPacked:TPasLLMFloatDynamicArray;const aGridWidth,aGridHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
       property Channels:TPasLLMInt32 read fChannels;
       property LatentChannels:TPasLLMInt32 read fLatents;
       property SpatialScale:TPasLLMInt32 read fScale;
       property Packing:TPasLLMInt32 read fPacking;
     end;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.SafeTensors,PasLLM.Arch.HeartMuLa.Transformer;

constructor TPasLLMQwenImageVAE.Create(const aDirectory:string;const aOps:TPasLLMCondLayers);
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    Widths,Scales,Mean,Std,Temporal:TPasJSONItemArray;
    Index:TPasLLMInt32;
begin

 inherited Create(aDirectory,aOps);

 Stream:=TFileStream.Create(IncludeTrailingPathDelimiter(aDirectory)+'config.json',fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   if TPasJSON.GetString(Config.Properties['_class_name'])='AutoencoderKLQwenImage21' then begin
    fPacking:=1;
    fResidualStages:=TPasJSON.GetBoolean(Config.Properties['is_residual'],true);
    fChannels:=TPasJSON.GetInt64(Config.Properties['in_channels'],4);
    if (TPasJSON.GetInt64(Config.Properties['out_channels'],4)<>fChannels) or
       (Config.Properties['patch_size'] is TPasJSONItemNumber) then begin
     raise EReadError.Create('Unsupported Qwen-Image-2.1 VAE channel or patch config');
    end;
   end else if TPasJSON.GetString(Config.Properties['_class_name'])='AutoencoderKLQwenImage' then begin
    fPacking:=2;
    fChannels:=TPasJSON.GetInt64(Config.Properties['input_channels'],3);
   end else begin
    raise EReadError.Create('Unknown Qwen-Image VAE architecture');
   end;

   Widths:=Config.Properties['dim_mult'] as TPasJSONItemArray;
   Scales:=Config.Properties['attn_scales'] as TPasJSONItemArray;
   Mean:=Config.Properties['latents_mean'] as TPasJSONItemArray;
   Std:=Config.Properties['latents_std'] as TPasJSONItemArray;
   fLatents:=TPasJSON.GetInt64(Config.Properties['z_dim'],16);
   fBlocks:=TPasJSON.GetInt64(Config.Properties['num_res_blocks'],2);
   fStages:=Widths.Count;

   if ((fChannels<>3) and (fChannels<>4)) or (fLatents<1) or (fLatents>1024) or (fStages<1) or
      (fStages>10) or (fBlocks<1) or (fBlocks>32) or (Scales.Count<>0) or
      (Mean.Count<>fLatents) or (Std.Count<>fLatents) then begin
    raise EReadError.Create('Unsupported Qwen-Image VAE dimensions or attention scales');
   end;
   fScale:=1 shl (fStages-1);
   if fResidualStages then begin
    Temporal:=Config.Properties['temperal_downsample'] as TPasJSONItemArray;
    if Temporal.Count<>(fStages-1) then begin
     raise EReadError.Create('Qwen-Image-2.1 VAE resampling stages disagree');
    end;
    SetLength(fTemporal,fStages);
    for Index:=0 to fStages-2 do begin
     fTemporal[Index]:=1+ord(TPasJSON.GetBoolean(Temporal[Index]));
    end;
    fTemporal[fStages-1]:=1;
   end;
   SetLength(fMean,fLatents);
   SetLength(fStd,fLatents);
   for Index:=0 to fLatents-1 do begin
    fMean[Index]:=TPasJSON.GetNumber(Mean[Index]);
    fStd[Index]:=TPasJSON.GetNumber(Std[Index]);
    if (fStd[Index]<=0) or IsNan(fStd[Index]) or IsInfinite(fStd[Index]) or IsNan(fMean[Index]) or IsInfinite(fMean[Index]) then begin
     raise EReadError.Create('Invalid Qwen-Image VAE latent distribution');
    end;
   end;
  finally
   FreeAndNil(Root);
  end;
 finally
  FreeAndNil(Stream);
 end;

end;

function TPasLLMQwenImageVAE.Map(const aWidth,aHeight,aChannels:TPasLLMInt32):TMap;
begin

 if (aWidth<=0) or (aHeight<=0) or (aChannels<=0) or
    ((TPasLLMInt64(aWidth)*aHeight)>(min(TPasLLMInt64(high(TPasLLMSizeInt)) div SizeOf(TPasLLMFloat),
                                          TPasLLMInt64(high(TPasLLMInt32))) div aChannels)) then begin
  raise EArgumentException.Create('Invalid Qwen-Image VAE feature map dimensions');
 end;

 result:=Default(TMap);
 result.Width:=aWidth;
 result.Height:=aHeight;
 result.Channels:=aChannels;
 SetLength(result.Values,(aWidth*aHeight)*aChannels);

end;

function TPasLLMQwenImageVAE.Conv(const aInput:TMap;const aName:string;const aStride:TPasLLMInt32;const aUp:boolean):TMap;
const TileElements=1024*1024;
var Filter:TPasLLMSafeTensorsTensor;
    Stored,Weight,Bias,Patches,Product:TPasLLMFloatDynamicArray;
    Rank,Kernel,Temporal,Outputs,Inputs,FilterWidth,Size,Upscale,Padding:TPasLLMInt32;
    Output,Channel,First,Rows,Row,X,Y,SourceX,SourceY,KX,KY,Index,FromIndex,ToIndex:TPasLLMInt32;
begin

 // In a still image only the last temporal slice of a zero-padded causal 3-D convolution contributes.
 Filter:=fWeights.Find(aName+'.weight');
 if not assigned(Filter) then begin
  raise EReadError.Create('Missing Qwen-Image VAE filter '+aName);
 end;
 Rank:=length(Filter.Shape);
 if (Rank<>4) and (Rank<>5) then begin
  raise EReadError.Create('Invalid Qwen-Image VAE filter rank '+aName);
 end;
 Inputs:=aInput.Channels;
 Kernel:=Filter.Shape[Rank-1];
 Temporal:=1;
 if Rank=5 then begin
  Temporal:=Filter.Shape[2];
 end;
 if ((Kernel<>1) and (Kernel<>3)) or (Filter.Shape[Rank-2]<>Kernel) or
    ((Temporal<>1) and (Temporal<>3)) or (Filter.Shape[1]<>Inputs) or (Filter.Shape[0]<=0) or
    (Filter.Shape[0]>32768) then begin
  raise EReadError.Create('Invalid Qwen-Image VAE filter dimensions '+aName);
 end;
 Outputs:=Filter.Shape[0];
 Size:=Kernel*Kernel;
 FilterWidth:=Inputs*Size;
 Stored:=Filter.ReadAsFloats;
 Bias:=Tensor(aName+'.bias',[Outputs]).ReadAsFloats;

 if Temporal=1 then begin
  Weight:=Stored;
 end else begin
  SetLength(Weight,Outputs*FilterWidth);
  for Output:=0 to Outputs-1 do begin
   for Channel:=0 to Inputs-1 do begin
    ToIndex:=((Output*Inputs)+Channel)*Size;
    FromIndex:=(((Output*Inputs)+Channel)*Temporal+(Temporal-1))*Size;
    Move(Stored[FromIndex],Weight[ToIndex],Size*SizeOf(TPasLLMFloat));
   end;
  end;
 end;
 Stored:=nil;

 // Upsampling reads nearest neighbours in place. Downsampling has padding on the right and bottom only.
 Upscale:=1+ord(aUp);
 if (aInput.Width>high(TPasLLMInt32) div Upscale) or (aInput.Height>high(TPasLLMInt32) div Upscale) then begin
  raise EArgumentException.Create('Qwen-Image VAE upsample exceeds addressable size');
 end;
 result:=Map((aInput.Width*Upscale) div aStride,(aInput.Height*Upscale) div aStride,Outputs);
 Padding:=0;
 if aStride=1 then begin
  Padding:=Kernel div 2;
 end;

 // Gather small row tiles for the existing CPU/GPU matrix kernels.
 First:=0;
 while First<(result.Width*result.Height) do begin
  Rows:=min((result.Width*result.Height)-First,max(1,TileElements div FilterWidth));
  SetLength(Patches,Rows*FilterWidth);
  Index:=0;
  for Row:=0 to Rows-1 do begin
   Y:=((First+Row) div result.Width)*aStride;
   X:=((First+Row) mod result.Width)*aStride;
   for Channel:=0 to Inputs-1 do begin
    for KY:=0 to Kernel-1 do begin
     SourceY:=(Y+KY)-Padding;
     for KX:=0 to Kernel-1 do begin
      SourceX:=(X+KX)-Padding;
      if (SourceX>=0) and (SourceY>=0) and (SourceX<(aInput.Width*Upscale)) and (SourceY<(aInput.Height*Upscale)) then begin
       FromIndex:=(((SourceY div Upscale)*aInput.Width)+(SourceX div Upscale))*Inputs;
       Patches[Index]:=aInput.Values[FromIndex+Channel];
      end else begin
       Patches[Index]:=0;
      end;
      inc(Index);
     end;
    end;
   end;
  end;

  Product:=HeartProject(fOps,Patches,Weight,FilterWidth);
  for Row:=0 to Rows-1 do begin
   for Output:=0 to Outputs-1 do begin
    result.Values[((First+Row)*Outputs)+Output]:=Product[(Row*Outputs)+Output]+Bias[Output];
   end;
  end;
  inc(First,Rows);
 end;

end;

function TPasLLMQwenImageVAE.Norm(const aInput:TMap;const aName:string;const aActivate:boolean):TMap;
var Gamma:TPasLLMSafeTensorsTensor;
    Weight:TPasLLMFloatDynamicArray;
    Row,Offset,Column:TPasLLMInt32;
    Sum,Factor,X:TPasLLMDouble;
begin

 Gamma:=fWeights.Find(aName+'.gamma');
 if (not assigned(Gamma)) or (Gamma.CountElements<>aInput.Channels) then begin
  raise EReadError.Create('Invalid Qwen-Image VAE normalization '+aName);
 end;
 Weight:=Gamma.ReadAsFloats;
 result:=Map(aInput.Width,aInput.Height,aInput.Channels);
 for Row:=0 to (aInput.Width*aInput.Height)-1 do begin
  Offset:=Row*aInput.Channels;
  Sum:=0.0;
  for Column:=0 to aInput.Channels-1 do begin
   Sum:=Sum+sqr(TPasLLMDouble(aInput.Values[Offset+Column]));
  end;
  Factor:=sqrt(aInput.Channels)/max(sqrt(Sum),1e-12);

  for Column:=0 to aInput.Channels-1 do begin
   X:=(aInput.Values[Offset+Column]*Factor)*Weight[Column];
   if aActivate then begin
    if X<0 then begin
     X:=(X*exp(X))/(1+exp(X));
    end else begin
     X:=X/(1+exp(-X));
    end;
   end;
   result.Values[Offset+Column]:=X;
  end;
 end;

end;

function TPasLLMQwenImageVAE.Residual(const aInput:TMap;const aName:string):TMap;
var Skip:TMap;
    Index:TPasLLMInt32;
begin

 result:=Conv(Norm(aInput,aName+'.norm1',true),aName+'.conv1');
 result:=Conv(Norm(result,aName+'.norm2',true),aName+'.conv2');

 if aInput.Channels<>result.Channels then begin
  Skip:=Conv(aInput,aName+'.conv_shortcut');
 end else begin
  Skip:=aInput;
 end;
 for Index:=0 to high(result.Values) do begin
  result.Values[Index]:=result.Values[Index]+Skip.Values[Index];
 end;

end;

function TPasLLMQwenImageVAE.Middle(const aInput:TMap;const aName:string):TMap;
var Skip,QKV:TMap;
    Q,K,V:TPasLLMFloatDynamicArray;
    Channels,Row,Offset,Index:TPasLLMInt32;
begin

 Skip:=Residual(aInput,aName+'.resnets.0');
 QKV:=Conv(Norm(Skip,aName+'.attentions.0.norm',false),aName+'.attentions.0.to_qkv');
 Channels:=Skip.Channels;
 if QKV.Channels<>(3*Channels) then begin
  raise EReadError.Create('Invalid Qwen-Image VAE attention channels');
 end;

 SetLength(Q,length(Skip.Values));
 SetLength(K,length(Skip.Values));
 SetLength(V,length(Skip.Values));
 for Row:=0 to (Skip.Width*Skip.Height)-1 do begin
  Offset:=Row*Channels;
  Move(QKV.Values[3*Offset],Q[Offset],Channels*SizeOf(TPasLLMFloat));
  Move(QKV.Values[(3*Offset)+Channels],K[Offset],Channels*SizeOf(TPasLLMFloat));
  Move(QKV.Values[(3*Offset)+(2*Channels)],V[Offset],Channels*SizeOf(TPasLLMFloat));
 end;

 result:=Skip;
 result.Values:=Attend(Q,K,V,Channels,Channels);
 result:=Conv(result,aName+'.attentions.0.proj');
 for Index:=0 to high(result.Values) do begin
  result.Values[Index]:=result.Values[Index]+Skip.Values[Index];
 end;
 result:=Residual(result,aName+'.resnets.1');

end;

procedure TPasLLMQwenImageVAE.AddDownShortcut(var aOutput:TMap;const aInput:TMap;const aSpace,aTime:TPasLLMInt32);
var X,Y,Channel,I,GroupSize,PackedIndex,Offset,Source,Plane,Position:TPasLLMInt32;
    Sum:TPasLLMFloat;
begin

 // Group consecutive channels of a space-to-depth image. The single frame occupies the last temporal slot.
 Plane:=sqr(aSpace);
 if (((aInput.Channels*Plane)*aTime) mod aOutput.Channels)<>0 then begin
  raise EReadError.Create('Incompatible Qwen-Image-2.1 VAE downsample shortcut');
 end;
 GroupSize:=((aInput.Channels*Plane)*aTime) div aOutput.Channels;
 for Y:=0 to aOutput.Height-1 do begin
  for X:=0 to aOutput.Width-1 do begin
   Offset:=((Y*aOutput.Width)+X)*aOutput.Channels;
   for Channel:=0 to aOutput.Channels-1 do begin
    Sum:=0.0;
    for I:=0 to GroupSize-1 do begin
     PackedIndex:=(Channel*GroupSize)+I;
     if ((PackedIndex div Plane) mod aTime)=(aTime-1) then begin
      Position:=((((Y*aSpace)+((PackedIndex mod Plane) div aSpace))*aInput.Width)+(X*aSpace))+(PackedIndex mod aSpace);
      Source:=(Position*aInput.Channels)+(PackedIndex div (Plane*aTime));
      Sum:=Sum+aInput.Values[Source];
     end;
    end;
    aOutput.Values[Offset+Channel]:=aOutput.Values[Offset+Channel]+(Sum/GroupSize);
   end;
  end;
 end;

end;

procedure TPasLLMQwenImageVAE.AddUpShortcut(var aOutput:TMap;const aInput:TMap;const aTime:TPasLLMInt32);
var X,Y,Channel,Repeats,Offset,Source,Phase:TPasLLMInt32;
begin

 // Duplicate input channels, then perform depth-to-space at the last temporal phase of the first frame.
 if (((aOutput.Channels*4)*aTime) mod aInput.Channels)<>0 then begin
  raise EReadError.Create('Incompatible Qwen-Image-2.1 VAE upsample shortcut');
 end;
 Repeats:=((aOutput.Channels*4)*aTime) div aInput.Channels;
 for Y:=0 to aOutput.Height-1 do begin
  for X:=0 to aOutput.Width-1 do begin
   Offset:=((Y*aOutput.Width)+X)*aOutput.Channels;
   Source:=(((Y div 2)*aInput.Width)+(X div 2))*aInput.Channels;
   Phase:=(((aTime-1)*4)+((Y mod 2)*2))+(X mod 2);
   for Channel:=0 to aOutput.Channels-1 do begin
    aOutput.Values[Offset+Channel]:=aOutput.Values[Offset+Channel]+
                                    aInput.Values[Source+((((Channel*aTime)*4)+Phase) div Repeats)];
   end;
  end;
 end;

end;

function TPasLLMQwenImageVAE.Encode(const aPixels:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Image,Skip:TMap;
    GridWidth,Stage,Block,Layer,Y,X,Channel,KY,KX,Source,Target:TPasLLMInt32;
    Prefix:string;
begin

 if (aWidth<=0) or (aHeight<=0) or ((aWidth mod (fPacking*fScale))<>0) or ((aHeight mod (fPacking*fScale))<>0) or
    ((TPasLLMInt64(aWidth)*aHeight)<>(length(aPixels) div fChannels)) or ((length(aPixels) mod fChannels)<>0) then begin
  raise EArgumentException.Create('Invalid Qwen-Image VAE image dimensions');
 end;
 Image:=Default(TMap);
 Image.Width:=aWidth;
 Image.Height:=aHeight;
 Image.Channels:=fChannels;
 Image.Values:=aPixels;

 Image:=Conv(Image,'encoder.conv_in');
 Skip:=Default(TMap);
 Layer:=0;
 for Stage:=0 to fStages-1 do begin
  Prefix:='encoder.down_blocks.'+IntToStr(Stage);
  if fResidualStages then begin
   Skip:=Image;
  end;
  for Block:=0 to fBlocks-1 do begin
   if fResidualStages then begin
    Image:=Residual(Image,Prefix+'.resnets.'+IntToStr(Block));
   end else begin
    Image:=Residual(Image,'encoder.down_blocks.'+IntToStr(Layer));
   end;
   inc(Layer);
  end;
  if Stage<(fStages-1) then begin
   if fResidualStages then begin
    Image:=Conv(Image,Prefix+'.downsampler.resample.1',2);
    AddDownShortcut(Image,Skip,2,fTemporal[Stage]);
   end else begin
    Image:=Conv(Image,'encoder.down_blocks.'+IntToStr(Layer)+'.resample.1',2);
   end;
   inc(Layer);
  end else if fResidualStages then begin
   AddDownShortcut(Image,Skip,1,1);
  end;
 end;

 Image:=Middle(Image,'encoder.mid_block');
 Image:=Conv(Norm(Image,'encoder.norm_out',true),'encoder.conv_out');
 Image:=Conv(Image,'quant_conv');
 if Image.Channels<>(2*fLatents) then begin
  raise EReadError.Create('Qwen-Image VAE posterior width disagrees with z_dim');
 end;

 // Edits use the mean of the posterior. Convert to the model's normalized packed layout.
 result:=nil;
 GridWidth:=Image.Width div fPacking;
 SetLength(result,(Image.Width*Image.Height)*fLatents);
 Target:=0;
 for Y:=0 to (Image.Height div fPacking)-1 do begin
  for X:=0 to GridWidth-1 do begin
   for Channel:=0 to fLatents-1 do begin
    for KY:=0 to fPacking-1 do begin
     for KX:=0 to fPacking-1 do begin
      Source:=((((fPacking*Y)+KY)*Image.Width)+((fPacking*X)+KX))*Image.Channels;
      result[Target]:=(Image.Values[Source+Channel]-fMean[Channel])/fStd[Channel];
      inc(Target);
     end;
    end;
   end;
  end;
 end;

end;

function TPasLLMQwenImageVAE.Decode(const aPacked:TPasLLMFloatDynamicArray;const aGridWidth,aGridHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Image,Skip:TMap;
    Y,X,Channel,KY,KX,Source,Target,Stage,Block,Index:TPasLLMInt32;
    Prefix:string;
begin

 if (aGridWidth<=0) or (aGridHeight<=0) or
    ((TPasLLMInt64(aGridWidth)*aGridHeight)<>(length(aPacked) div (sqr(fPacking)*fLatents))) or
    ((length(aPacked) mod (sqr(fPacking)*fLatents))<>0) then begin
  raise EArgumentException.Create('Invalid Qwen-Image VAE packed latent dimensions');
 end;
 Image:=Map(fPacking*aGridWidth,fPacking*aGridHeight,fLatents);
 Source:=0;

 // Reverse the token packing and restore the channel-specific latent distribution.
 for Y:=0 to aGridHeight-1 do begin
  for X:=0 to aGridWidth-1 do begin
   for Channel:=0 to fLatents-1 do begin
    for KY:=0 to fPacking-1 do begin
     for KX:=0 to fPacking-1 do begin
      Target:=((((fPacking*Y)+KY)*Image.Width)+((fPacking*X)+KX))*fLatents;
      Image.Values[Target+Channel]:=(aPacked[Source]*fStd[Channel])+fMean[Channel];
      inc(Source);
     end;
    end;
   end;
  end;
 end;

 Image:=Conv(Image,'post_quant_conv');
 Image:=Conv(Image,'decoder.conv_in');
 Image:=Middle(Image,'decoder.mid_block');
 Skip:=Default(TMap);
 for Stage:=0 to fStages-1 do begin
  Prefix:='decoder.up_blocks.'+IntToStr(Stage);
  if fResidualStages then begin
   Skip:=Image;
  end;
  for Block:=0 to fBlocks do begin
   Image:=Residual(Image,Prefix+'.resnets.'+IntToStr(Block));
  end;
  if Stage<(fStages-1) then begin
   if fResidualStages then begin
    Image:=Conv(Image,Prefix+'.upsampler.resample.1',1,true);
    AddUpShortcut(Image,Skip,fTemporal[(fStages-2)-Stage]);
   end else begin
    Image:=Conv(Image,Prefix+'.upsamplers.0.resample.1',1,true);
   end;
  end;
 end;

 Image:=Conv(Norm(Image,'decoder.norm_out',true),'decoder.conv_out');
 if Image.Channels<>fChannels then begin
  raise EReadError.Create('Qwen-Image VAE decoder channels disagree with config');
 end;
 result:=Image.Values;
 for Index:=0 to high(result) do begin
  result[Index]:=min(1.0,max(-1.0,result[Index]));
 end;

end;

end.
