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
unit PasLLM.Arch.QwenImage.Pipeline;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image,PasLLM.Image.Qwen3,PasLLM.Arch.QwenImage21;

function PasLLMQwenImage21Text(const aEncoder:TPasLLMImageQwen3;const aPrompt:TPasLLMUTF8String;
                              const aVisual:TPasLLMImageQwen3Visuals=nil):TPasLLMQwenImage21Prompt;

function PasLLMQwenImageGenerate(const aRoot:string;const aPrompt,aNegative:TPasLLMUTF8String;
                                 const aWidth,aHeight,aSteps:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                                 const aSeed:TPasLLMUInt64;const aExecution:TPasLLMImageExecution;
                                 const aInitialNoise:TPasLLMFloatDynamicArray=nil):TPasLLMImagePixels;

// The standard output resolution is 640 or 1024. Zero keeps a pre-sized RGBA reference.
function PasLLMQwenLayeredReference(const aSource:TPasLLMImagePixels;const aResolution:TPasLLMInt32):TPasLLMImagePixels;
function PasLLMQwenImageRewriteCanvas(const aRatio,aRatioFollow:TPasLLMUTF8String;const aReferences:TPasLLMImageLayers;
                                      out aWidth,aHeight:TPasLLMInt32;const aResolution:TPasLLMInt32=2048):boolean;
function PasLLMQwenImageEdit(const aRoot:string;const aPrompt,aNegative:TPasLLMUTF8String;const aReferences:TPasLLMImageLayers;
                             const aEditPlus:boolean;const aWidth,aHeight,aSteps:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                             const aSeed:TPasLLMUInt64;const aExecution:TPasLLMImageExecution;
                             const aInitialNoise:TPasLLMFloatDynamicArray=nil;const aPreSized:boolean=false):TPasLLMImagePixels;
function PasLLMQwenImageLayers(const aRoot:string;const aCaption,aNegative:TPasLLMUTF8String;
                               const aReference:TPasLLMImagePixels;const aLayers,aSteps:TPasLLMInt32;
                               const aGuidance:TPasLLMFloat;const aSeed:TPasLLMUInt64;const aExecution:TPasLLMImageExecution;
                               const aInitialNoise:TPasLLMFloatDynamicArray=nil;const aNormalizeCFG:boolean=false;
                               const aResolution:TPasLLMInt32=640;const aEnglishCaption:boolean=false):TPasLLMImageLayers;

function PasLLMQwenImage21Generate(const aRoot:string;const aPrompt,aNegative:TPasLLMUTF8String;
                                   const aWidth,aHeight,aSteps:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                                   const aSeed:TPasLLMUInt64;const aExecution:TPasLLMImageExecution;
                                   const aInitialNoise:TPasLLMFloatDynamicArray=nil;const aReferences:TPasLLMImageLayers=nil;
                                   const aResolution:TPasLLMInt32=1024):TPasLLMImagePixels;

implementation

uses SysUtils,Math,PasLLM.Backend.GPU,PasLLM.Image.Resize,PasLLM.Arch.Language,PasLLM.Arch.QwenImage.Vision,
     PasLLM.Arch.QwenImage.VAE,PasLLM.Arch.QwenImage.Text,PasLLM.Arch.QwenImage.DiT,
     PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.ACEStep.Condition.GPU,PasLLM.Arch.ACEStep.VAE;

type PQwenImagePixels=^TPasLLMImagePixels;

     TQwenImageProgress=class
      public
       Callback:TPasLLMImageProgress;
       procedure Step(const aCompleted,aTotal:TPasLLMInt32);
     end;

procedure TQwenImageProgress.Step(const aCompleted,aTotal:TPasLLMInt32);
begin
 PasLLMImageReport(Callback,TPasLLMImageStage.Denoiser,aCompleted,aTotal);
end;

function PasLLMQwenImage21Text(const aEncoder:TPasLLMImageQwen3;const aPrompt:TPasLLMUTF8String;
                              const aVisual:TPasLLMImageQwen3Visuals):TPasLLMQwenImage21Prompt;
const SystemMessage:TPasLLMUTF8String='<|im_start|>system'#10'Comprehend and analyze the provided prompt.<|im_end|>'#10;
var IDs,Expanded,Special:TPasLLMInt32DynamicArray;
    Hidden:TPasLLMFloatDynamicArray;
    Prompt,Prefix:TPasLLMUTF8String;
    Drop,Image,Row,Index,Count,PadID:TPasLLMInt32;
    Total:TPasLLMInt64;
begin

 // Keep the full system context for attention and drop its rows only after the last unnormalized decoder block.
 Drop:=length(aEncoder.Tokenizer.Encode(SystemMessage));
 Prompt:=aPrompt;
 if Prompt='' then begin
  Prompt:=' ';
 end;
 Prefix:=SystemMessage+'<|im_start|>user'#10;
 for Image:=0 to high(aVisual) do begin
  if Image>0 then begin
   Prefix:=Prefix+' ';
  end;
  Prefix:=Prefix+'<image'+TPasLLMUTF8String(IntToStr(Image+1))+'><|vision_start|><|image_pad|><|vision_end|>';
 end;
 IDs:=aEncoder.Tokenizer.Encode(Prefix+Prompt+'<|im_end|>'#10'<|im_start|>assistant'#10);
 result:=Default(TPasLLMQwenImage21Prompt);
 PadID:=-1;
 if length(aVisual)>0 then begin
  Special:=aEncoder.Tokenizer.Encode('<|image_pad|>');
  if length(Special)<>1 then begin
   raise EPasLLMImage.Create('Qwen3-VL tokenizer lacks the visual placeholder');
  end;
  PadID:=Special[0];
  Total:=length(IDs)-length(aVisual);
  for Image:=0 to high(aVisual) do begin
   inc(Total,TPasLLMInt64(aVisual[Image].Tokens.Width)*aVisual[Image].Tokens.Height);
   if Total>high(TPasLLMInt32) div aEncoder.Width then begin
    raise ERangeError.Create('Qwen3-VL visual prompt exceeds supported size');
   end;
  end;
  SetLength(Expanded,Total);
  Image:=0;
  Count:=0;
  for Index:=0 to high(IDs) do begin
   if IDs[Index]=PadID then begin
    if Image>=length(aVisual) then begin
     raise EPasLLMImage.Create('Unexpected Qwen3-VL image placeholder');
    end;
    for Row:=0 to (aVisual[Image].Tokens.Width*aVisual[Image].Tokens.Height)-1 do begin
     Expanded[Count]:=PadID;
     inc(Count);
    end;
    inc(Image);
   end else begin
    Expanded[Count]:=IDs[Index];
    inc(Count);
   end;
  end;
  if (Count<>Total) or (Image<>length(aVisual)) then begin
   raise EPasLLMImage.Create('Qwen3-VL image placeholders disagree with the references');
  end;
  IDs:=Expanded;
  SetLength(result.ReferenceSlots,length(IDs)-Drop);
  for Index:=Drop to high(IDs) do begin
   result.ReferenceSlots[Index-Drop]:=ord(IDs[Index]=PadID);
  end;
 end;
 Hidden:=aEncoder.Hidden(IDs,[aEncoder.Depth],nil,aVisual,PadID);
 result.States:=copy(Hidden,Drop*aEncoder.Width,length(Hidden)-(Drop*aEncoder.Width));

end;

function Layers(const aBackend:TPasLLMBackendGPU;const aExecution:TPasLLMImageExecution):TPasLLMCondLayers;
begin

 if assigned(aBackend) then begin
  result:=TPasLLMCondLayersGPU.Create(aBackend,aExecution.Pool);
 end else begin
  result:=TPasLLMCondLayers.Create(aExecution.Pool);
 end;

end;

function InitialNoise(const aWidth,aHeight,aChannels:TPasLLMInt32;const aSeed:TPasLLMUInt64;
                      const aInitial:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Count:TPasLLMSizeInt;
    Seed:TPasLLMUInt64;
begin

 Count:=PasLLMImageValueCount(aWidth,aHeight,aChannels,SizeOf(TPasLLMFloat));
 if assigned(aInitial) then begin
  if length(aInitial)<>Count then begin
   raise EPasLLMImage.Create('Invalid Qwen-Image initial noise shape');
  end;
  result:=aInitial;
 end else begin
  result:=nil;
  SetLength(result,Count);
  Seed:=aSeed;
  PasLLMFillNormalNoise(result,Seed);
 end;

end;

function Decode(const aPath:string;const aLatents:TPasLLMFloatDynamicArray;
                const aWidth,aHeight:TPasLLMInt32;const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;
var Ops:TPasLLMCondLayers;
    VAE:TPasLLMQwenImageVAE;
    Decoded:TPasLLMFloatDynamicArray;
begin

 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,0,1);
 Ops:=Layers(aExecution.Decoder,aExecution);
 try
  VAE:=TPasLLMQwenImageVAE.Create(aPath+'vae',Ops);
  try
   Decoded:=VAE.Decode(aLatents,aWidth div 16,aHeight div 16);
   result:=TPasLLMImagePixels.FromDecoder(Decoded,aWidth,aHeight,VAE.Channels);
  finally
   FreeAndNil(VAE);
  end;
 finally
  FreeAndNil(Ops);
 end;
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,1,1);

end;

procedure EncodeText(const aPath:string;const aPrompt,aNegative:TPasLLMUTF8String;const aGuidance:TPasLLMFloat;
                     const aExecution:TPasLLMImageExecution;out aPositiveStates,aNegativeStates:TPasLLMFloatDynamicArray;
                     const aCaptionImage:PQwenImagePixels=nil;const aEnglishCaption:boolean=false);
var Encoder:TPasLLMQwenImageText;
    Vision:TPasLLMQwenImageVision;
    Caption:TPasLLMUTF8String;
    Visual:TPasLLMLanguageImageTokens;
    Ops:TPasLLMCondLayers;
begin

 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,0,1);
 Ops:=Layers(aExecution.TextEncoder,aExecution);
 try
  Encoder:=TPasLLMQwenImageText.Create(aPath+'text_encoder',aPath+'tokenizer',Ops);
  try
   Caption:=aPrompt;
   if assigned(aCaptionImage) and (trim(Caption)='') then begin
    Vision:=TPasLLMQwenImageVision.Create(aPath+'text_encoder',aPath+'processor'+PathDelim+'preprocessor_config.json',Ops);
    try
     Visual:=Vision.Encode(aCaptionImage^);
    finally
     FreeAndNil(Vision);
    end;
    Caption:=Encoder.Caption(Visual,aEnglishCaption,aExecution.Progress);
   end;
   aPositiveStates:=Encoder.Encode(Caption);
   aNegativeStates:=nil;
   if aGuidance>1 then begin
    aNegativeStates:=Encoder.Encode(aNegative);
   end;
  finally
   FreeAndNil(Encoder);
  end;
 finally
  FreeAndNil(Ops);
 end;
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,1,1);

end;

function PasLLMQwenImageGenerate(const aRoot:string;const aPrompt,aNegative:TPasLLMUTF8String;
                                 const aWidth,aHeight,aSteps:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                                 const aSeed:TPasLLMUInt64;const aExecution:TPasLLMImageExecution;
                                 const aInitialNoise:TPasLLMFloatDynamicArray):TPasLLMImagePixels;
var Model:TPasLLMQwenImageDiT;
    Ops:TPasLLMCondLayers;
    Progress:TQwenImageProgress;
    Positive,Negative,Noise,Latents:TPasLLMFloatDynamicArray;
    Grid:TPasLLMQwenImageGrid;
    Path:string;
begin

 if (aWidth<16) or (aHeight<16) or ((aWidth mod 16)<>0) or ((aHeight mod 16)<>0) or (aSteps<=0) then begin
  raise EPasLLMImage.Create('Qwen-Image requires positive step counts and image dimensions divisible by 16');
 end;
 Path:=IncludeTrailingPathDelimiter(aRoot);
 Grid.Frames:=1;
 Grid.Width:=aWidth div 16;
 Grid.Height:=aHeight div 16;
 EncodeText(Path,aPrompt,aNegative,aGuidance,aExecution,Positive,Negative);

 Ops:=Layers(aExecution.Denoiser,aExecution);
 try
  Model:=TPasLLMQwenImageDiT.Create(Path+'transformer',Ops);
  try
   Noise:=InitialNoise(Grid.Width,Grid.Height,Model.Channels,aSeed,aInitialNoise);
   Progress:=TQwenImageProgress.Create;
   try
    Progress.Callback:=aExecution.Progress;
    Latents:=Model.Sample(Path+'scheduler'+PathDelim+'scheduler_config.json',Noise,nil,Positive,Negative,
                          [Grid],aSteps,aGuidance,-1,false,Progress.Step);
   finally
    FreeAndNil(Progress);
   end;
  finally
   FreeAndNil(Model);
  end;
 finally
  FreeAndNil(Ops);
 end;
 result:=Decode(Path,Latents,aWidth,aHeight,aExecution);

end;

procedure BucketSize(const aSource:TPasLLMImagePixels;const aResolution:TPasLLMInt32;out aWidth,aHeight:TPasLLMInt32);
var Ratio,Width:TPasLLMDouble;
begin

 aSource.Validate;
 if aResolution=0 then begin
  aWidth:=aSource.Width;
  aHeight:=aSource.Height;
 end else begin
  Ratio:=aSource.Width/aSource.Height;
  Width:=sqrt(sqr(aResolution)*Ratio);
  aWidth:=round(Width/32)*32;
  aHeight:=round((Width/Ratio)/32)*32;
 end;

end;

function ReferenceBucket(const aSource:TPasLLMImagePixels;const aResolution:TPasLLMInt32;const aAlpha:boolean):TPasLLMImagePixels;
var Width,Height:TPasLLMInt32;
begin

 BucketSize(aSource,aResolution,Width,Height);
 result:=PasLLMImageResize(aSource,Width,Height,aAlpha);

end;

function PasLLMQwenImageRewriteCanvas(const aRatio,aRatioFollow:TPasLLMUTF8String;const aReferences:TPasLLMImageLayers;
                                      out aWidth,aHeight:TPasLLMInt32;const aResolution:TPasLLMInt32):boolean;
type TCanvas=record
      Ratio:string[4];
      Width:TPasLLMInt32;
      Height:TPasLLMInt32;
     end;
const Canvases:array[0..6] of TCanvas=
       (
        (Ratio:'1:1';Width:2048;Height:2048),
        (Ratio:'4:3';Width:2400;Height:1792),
        (Ratio:'3:4';Width:1792;Height:2400),
        (Ratio:'3:2';Width:2528;Height:1696),
        (Ratio:'2:3';Width:1696;Height:2528),
        (Ratio:'16:9';Width:2752;Height:1536),
        (Ratio:'9:16';Width:1536;Height:2752)
       );
var Index:TPasLLMInt32;
begin

 result:=false;
 aWidth:=0;
 aHeight:=0;
 if aResolution<=0 then begin
  raise EPasLLMImage.Create('Qwen-Image prompt enhancer needs a positive canvas resolution');
 end;

 if (aRatio='') and (copy(aRatioFollow,1,6)='<image') and (length(aRatioFollow)>=8) and
    (aRatioFollow[length(aRatioFollow)]='>') and TryStrToInt(copy(aRatioFollow,7,length(aRatioFollow)-7),Index) and
    (Index>=1) and (Index<=length(aReferences)) then begin
  BucketSize(aReferences[Index-1],aResolution,aWidth,aHeight);
  result:=true;
  exit;
 end;

 // Preserve the model card's hand-picked canvases at its preferred 2048-pixel resolution.
 for Index:=low(Canvases) to high(Canvases) do begin
  if aRatio=Canvases[Index].Ratio then begin
   aWidth:=max(1,round((Canvases[Index].Width/32)*(aResolution/2048)))*32;
   aHeight:=max(1,round((Canvases[Index].Height/32)*(aResolution/2048)))*32;
   result:=true;
   exit;
  end;
 end;

end;

function PasLLMQwenLayeredReference(const aSource:TPasLLMImagePixels;const aResolution:TPasLLMInt32):TPasLLMImagePixels;
begin

 if (aResolution<>0) and (aResolution<>640) and (aResolution<>1024) then begin
  raise EPasLLMImage.Create('Qwen-Image-Layered resolution must be 640, 1024, or zero for a pre-sized image');
 end;
 result:=ReferenceBucket(aSource,aResolution,true);

end;

function PasLLMQwenImageEdit(const aRoot:string;const aPrompt,aNegative:TPasLLMUTF8String;const aReferences:TPasLLMImageLayers;
                             const aEditPlus:boolean;const aWidth,aHeight,aSteps:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                             const aSeed:TPasLLMUInt64;const aExecution:TPasLLMImageExecution;
                             const aInitialNoise:TPasLLMFloatDynamicArray;const aPreSized:boolean):TPasLLMImagePixels;
var Encoder:TPasLLMQwenImageText;
    Vision:TPasLLMQwenImageVision;
    Model:TPasLLMQwenImageDiT;
    VAE:TPasLLMQwenImageVAE;
    Ops:TPasLLMCondLayers;
    Progress:TQwenImageProgress;
    Grids:array of TPasLLMQwenImageGrid;
    Images:array of TPasLLMLanguageImageTokens;
    Source:TPasLLMImagePixels;
    Reference,Positive,Negative,Latents,Noise,Input,Encoded:TPasLLMFloatDynamicArray;
    Path:string;
    VisualSide,VAESide,Index,Pixel,Channel,Offset,Width,Height:TPasLLMInt32;
begin

 if (length(aReferences)=0) or ((not aEditPlus) and (length(aReferences)<>1)) or (aSteps<=0) or (aWidth<0) or (aHeight<0) then begin
  raise EPasLLMImage.Create('Invalid Qwen-Image edit references, dimensions or step count');
 end;
 Path:=IncludeTrailingPathDelimiter(aRoot);
 VAESide:=1024;
 VisualSide:=1024;
 if aEditPlus then begin
  VisualSide:=384;
 end;
 if aPreSized then begin
  VAESide:=0;
  VisualSide:=0;
 end;
 BucketSize(aReferences[high(aReferences)],VAESide,Width,Height);
 if aWidth<>0 then begin
  Width:=(aWidth div 16)*16;
 end;
 if aHeight<>0 then begin
  Height:=(aHeight div 16)*16;
 end;
 PasLLMImageValueCount(Width,Height,4,1);

 // The positive and negative instructions reuse the same visual tokens.
 SetLength(Images,length(aReferences));
 Ops:=Layers(aExecution.TextEncoder,aExecution);
 try
  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,0,length(aReferences)+1);
  Vision:=TPasLLMQwenImageVision.Create(Path+'text_encoder',Path+'processor'+PathDelim+'preprocessor_config.json',Ops);
  try
   for Index:=0 to high(aReferences) do begin
    Source:=ReferenceBucket(aReferences[Index],VisualSide,false);
    Images[Index]:=Vision.Encode(Source);
    PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,Index+1,length(aReferences)+1);
   end;
  finally
   FreeAndNil(Vision);
  end;
  Encoder:=TPasLLMQwenImageText.Create(Path+'text_encoder',Path+'tokenizer',Ops);
  try
   Positive:=Encoder.EncodeEdit(aPrompt,Images,aEditPlus);
   if aGuidance>1 then begin
    Negative:=Encoder.EncodeEdit(aNegative,Images,aEditPlus);
   end;
  finally
   FreeAndNil(Encoder);
  end;
  Images:=nil;
  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,length(aReferences)+1,length(aReferences)+1);
 finally
  FreeAndNil(Ops);
 end;

 // Diffusion receives a second, spatially larger representation of each edit reference.
 SetLength(Grids,length(aReferences)+1);
 Grids[0].Frames:=1;
 Grids[0].Width:=Width div 16;
 Grids[0].Height:=Height div 16;
 Ops:=Layers(aExecution.Decoder,aExecution);
 try
  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.ReferenceEncoder,0,length(aReferences));
  VAE:=TPasLLMQwenImageVAE.Create(Path+'vae',Ops);
  try
   if VAE.Channels<>3 then begin
    raise EPasLLMImage.Create('Qwen-Image Edit requires the RGB autoencoder');
   end;
   Reference:=nil;
   for Index:=0 to high(aReferences) do begin
    Source:=ReferenceBucket(aReferences[Index],VAESide,false);
    Grids[Index+1].Frames:=1;
    Grids[Index+1].Width:=Source.Width div 16;
    Grids[Index+1].Height:=Source.Height div 16;
    SetLength(Input,PasLLMImageValueCount(Source.Width,Source.Height,3,SizeOf(TPasLLMFloat)));
    for Pixel:=0 to (length(Input) div 3)-1 do begin
     for Channel:=0 to 2 do begin
      Input[(Pixel*3)+Channel]:=((Source.RGBA[(Pixel*4)+Channel]/255.0)*2.0)-1.0;
     end;
    end;
    Encoded:=VAE.Encode(Input,Source.Width,Source.Height);
    Offset:=length(Reference);
    if length(Encoded)>high(TPasLLMInt32)-Offset then begin
     raise ERangeError.Create('Qwen-Image edit latent sequence exceeds supported size');
    end;
    SetLength(Reference,Offset+length(Encoded));
    Move(Encoded[0],Reference[Offset],length(Encoded)*SizeOf(TPasLLMFloat));
    PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.ReferenceEncoder,Index+1,length(aReferences));
   end;
   Encoded:=nil;
   Input:=nil;
  finally
   FreeAndNil(VAE);
  end;
 finally
  FreeAndNil(Ops);
 end;

 Ops:=Layers(aExecution.Denoiser,aExecution);
 try
  Model:=TPasLLMQwenImageDiT.Create(Path+'transformer',Ops);
  try
   Noise:=InitialNoise(Grids[0].Width,Grids[0].Height,Model.Channels,aSeed,aInitialNoise);
   Progress:=TQwenImageProgress.Create;
   try
    Progress.Callback:=aExecution.Progress;
    Latents:=Model.Sample(Path+'scheduler'+PathDelim+'scheduler_config.json',Noise,Reference,Positive,Negative,Grids,
                          aSteps,aGuidance,-1,false,Progress.Step);
   finally
    FreeAndNil(Progress);
   end;
  finally
   FreeAndNil(Model);
  end;
 finally
  FreeAndNil(Ops);
 end;
 result:=Decode(Path,Latents,Width,Height,aExecution);

end;

function PasLLMQwenImageLayers(const aRoot:string;const aCaption,aNegative:TPasLLMUTF8String;
                               const aReference:TPasLLMImagePixels;const aLayers,aSteps:TPasLLMInt32;
                               const aGuidance:TPasLLMFloat;const aSeed:TPasLLMUInt64;const aExecution:TPasLLMImageExecution;
                               const aInitialNoise:TPasLLMFloatDynamicArray;const aNormalizeCFG:boolean;
                               const aResolution:TPasLLMInt32;const aEnglishCaption:boolean):TPasLLMImageLayers;
var Model:TPasLLMQwenImageDiT;
    VAE:TPasLLMQwenImageVAE;
    Ops:TPasLLMCondLayers;
    Progress:TQwenImageProgress;
    Grids:array of TPasLLMQwenImageGrid;
    Source:TPasLLMImagePixels;
    Pixels,Reference,Noise,Positive,Negative,Latents,Decoded:TPasLLMFloatDynamicArray;
    Index,Layer,Count:TPasLLMInt32;
    Path:string;
begin

 Source:=PasLLMQwenLayeredReference(aReference,aResolution);
 if (aLayers<=0) or (aLayers>high(TPasLLMInt32)-2) or (aSteps<=0) or
    ((Source.Width mod 16)<>0) or ((Source.Height mod 16)<>0) then begin
  raise EPasLLMImage.Create('Layered requires positive layer and step counts and RGBA dimensions divisible by 16');
 end;
 Path:=IncludeTrailingPathDelimiter(aRoot);
 EncodeText(Path,aCaption,aNegative,aGuidance,aExecution,Positive,Negative,@Source,aEnglishCaption);

 // The reference is encoded once and stays fixed at every diffusion step.
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.ReferenceEncoder,0,1);
 Ops:=Layers(aExecution.Decoder,aExecution);
 try
  VAE:=TPasLLMQwenImageVAE.Create(Path+'vae',Ops);
  try
   if VAE.Channels<>4 then begin
    raise EPasLLMImage.Create('Layered requires an RGBA autoencoder');
   end;
   SetLength(Pixels,PasLLMImageValueCount(Source.Width,Source.Height,4,SizeOf(TPasLLMFloat)));
   for Index:=0 to high(Pixels) do begin
    Pixels[Index]:=((Source.RGBA[Index]/255.0)*2.0)-1.0;
   end;
   Reference:=VAE.Encode(Pixels,Source.Width,Source.Height);
   Pixels:=nil;
  finally
   FreeAndNil(VAE);
  end;
 finally
  FreeAndNil(Ops);
 end;
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.ReferenceEncoder,1,1);

 // Generate a composite and all layers jointly. Append the encoded reference as the last rotary grid.
 if length(Reference)>high(TPasLLMInt32) div (aLayers+2) then begin
  raise EPasLLMImage.Create('Layered token sequence exceeds the supported size');
 end;
 SetLength(Grids,aLayers+2);
 for Layer:=0 to high(Grids) do begin
  Grids[Layer].Frames:=1;
  Grids[Layer].Width:=Source.Width div 16;
  Grids[Layer].Height:=Source.Height div 16;
 end;
 Ops:=Layers(aExecution.Denoiser,aExecution);
 try
  Model:=TPasLLMQwenImageDiT.Create(Path+'transformer',Ops);
  try
   Count:=length(Reference);
   Noise:=InitialNoise(Grids[0].Width,Grids[0].Height*(aLayers+1),Model.Channels,aSeed,aInitialNoise);
   Progress:=TQwenImageProgress.Create;
   try
    Progress.Callback:=aExecution.Progress;
    Latents:=Model.Sample(Path+'scheduler'+PathDelim+'scheduler_config.json',Noise,Reference,Positive,Negative,Grids,
                          aSteps,aGuidance,0,aNormalizeCFG,Progress.Step);
   finally
    FreeAndNil(Progress);
   end;
  finally
   FreeAndNil(Model);
  end;
 finally
  FreeAndNil(Ops);
 end;

 // The composite occupies the first frame and is omitted from the RGBA layer stack.
 result:=nil;
 SetLength(result,aLayers);
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,0,aLayers);
 Ops:=Layers(aExecution.Decoder,aExecution);
 try
  VAE:=TPasLLMQwenImageVAE.Create(Path+'vae',Ops);
  try
   for Layer:=0 to aLayers-1 do begin
    Decoded:=VAE.Decode(copy(Latents,(Layer+1)*Count,Count),Grids[0].Width,Grids[0].Height);
    result[Layer]:=TPasLLMImagePixels.FromDecoder(Decoded,Source.Width,Source.Height,4);
    PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,Layer+1,aLayers);
   end;
  finally
   FreeAndNil(VAE);
  end;
 finally
  FreeAndNil(Ops);
 end;

end;

function PasLLMQwenImage21Generate(const aRoot:string;const aPrompt,aNegative:TPasLLMUTF8String;
                                   const aWidth,aHeight,aSteps:TPasLLMInt32;const aGuidance:TPasLLMFloat;
                                   const aSeed:TPasLLMUInt64;const aExecution:TPasLLMImageExecution;
                                   const aInitialNoise:TPasLLMFloatDynamicArray;const aReferences:TPasLLMImageLayers;
                                   const aResolution:TPasLLMInt32):TPasLLMImagePixels;
var Encoder:TPasLLMImageQwen3;
    Model:TPasLLMQwenImage21;
    Vision:TPasLLMQwenImageVision;
    VAE:TPasLLMQwenImageVAE;
    Ops:TPasLLMCondLayers;
    Progress:TQwenImageProgress;
    Positive,Negative:TPasLLMQwenImage21Prompt;
    Grids:array of TPasLLMQwenImage21Grid;
    Sources:TPasLLMImageLayers;
    Images:TPasLLMImageQwen3Visuals;
    Noise,Latents,Reference,Input,Encoded:TPasLLMFloatDynamicArray;
    Path,Processor:string;
    Index,Pixel,Offset,Width,Height:TPasLLMInt32;
begin

 if (aWidth<0) or (aHeight<0) or (aSteps<=0) or (aResolution<0) then begin
  raise EPasLLMImage.Create('Invalid Qwen-Image-2.1 resolution or step count');
 end;
 Width:=aResolution;
 Height:=aResolution;
 if length(aReferences)>0 then begin
  BucketSize(aReferences[high(aReferences)],aResolution,Width,Height);
 end;
 if aWidth<>0 then begin
  Width:=(aWidth div 32)*32;
 end;
 if aHeight<>0 then begin
  Height:=(aHeight div 32)*32;
 end;
 PasLLMImageValueCount(Width,Height,4,1);
 Path:=IncludeTrailingPathDelimiter(aRoot);
 SetLength(Grids,length(aReferences)+1);
 Grids[high(Grids)].Width:=Width div 16;
 Grids[high(Grids)].Height:=Height div 16;
 Negative:=Default(TPasLLMQwenImage21Prompt);
 SetLength(Images,length(aReferences));
 SetLength(Sources,length(aReferences));

 // Release each component before opening the next checkpoint. CPU/GPU placement is independent by stage.
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,0,length(aReferences)+1);
 if length(aReferences)>0 then begin
  Processor:=Path+'processor'+PathDelim+'preprocessor_config.json';
  if not FileExists(Processor) then begin
   Processor:=Path+'processor'+PathDelim+'processor_config.json';
  end;
  Ops:=Layers(aExecution.TextEncoder,aExecution);
  try
   Vision:=TPasLLMQwenImageVision.Create(Path+'text_encoder',Processor,Ops);
   try
    for Index:=0 to high(aReferences) do begin
     Sources[Index]:=ReferenceBucket(aReferences[Index],aResolution,true);
     Grids[Index].Width:=Sources[Index].Width div 16;
     Grids[Index].Height:=Sources[Index].Height div 16;
     Images[Index].Tokens:=Vision.Encode(Sources[Index],Images[Index].DeepStack);
     PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,Index+1,length(aReferences)+1);
    end;
   finally
    FreeAndNil(Vision);
   end;
  finally
   FreeAndNil(Ops);
  end;
 end;
 Encoder:=TPasLLMImageQwen3.Create(Path+'text_encoder',Path+'processor'+PathDelim+'tokenizer.json',
                                    aExecution.Pool,aExecution.TextEncoder);
 try
  Positive:=PasLLMQwenImage21Text(Encoder,aPrompt,Images);
  if aGuidance>1 then begin
   Negative:=PasLLMQwenImage21Text(Encoder,aNegative,Images);
  end;
 finally
  FreeAndNil(Encoder);
 end;
 Images:=nil;
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,length(aReferences)+1,length(aReferences)+1);

 Reference:=nil;
 if length(Sources)>0 then begin
  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.ReferenceEncoder,0,length(Sources));
  Ops:=Layers(aExecution.Decoder,aExecution);
  try
   VAE:=TPasLLMQwenImageVAE.Create(Path+'vae',Ops);
   try
    if VAE.Channels<>4 then begin
     raise EPasLLMImage.Create('Qwen-Image-2.1 reference input requires the RGBA autoencoder');
    end;
    for Index:=0 to high(Sources) do begin
     SetLength(Input,PasLLMImageValueCount(Sources[Index].Width,Sources[Index].Height,4,SizeOf(TPasLLMFloat)));
     for Pixel:=0 to high(Input) do begin
      Input[Pixel]:=((Sources[Index].RGBA[Pixel]/255.0)*2.0)-1.0;
     end;
     Encoded:=VAE.Encode(Input,Sources[Index].Width,Sources[Index].Height);
     Offset:=length(Reference);
     if length(Encoded)>high(TPasLLMInt32)-Offset then begin
      raise ERangeError.Create('Qwen-Image-2.1 latent reference sequence exceeds supported size');
     end;
     SetLength(Reference,Offset+length(Encoded));
     Move(Encoded[0],Reference[Offset],length(Encoded)*SizeOf(TPasLLMFloat));
     PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.ReferenceEncoder,Index+1,length(Sources));
    end;
    Input:=nil;
    Encoded:=nil;
   finally
    FreeAndNil(VAE);
   end;
  finally
   FreeAndNil(Ops);
  end;
  Sources:=nil;
 end;

 Ops:=Layers(aExecution.Denoiser,aExecution);
 try
  Model:=TPasLLMQwenImage21.Create(Path+'transformer',Ops);
  try
   Noise:=InitialNoise(Grids[high(Grids)].Width,Grids[high(Grids)].Height,Model.Channels,aSeed,aInitialNoise);

   Progress:=TQwenImageProgress.Create;
   try
    Progress.Callback:=aExecution.Progress;
    Latents:=Model.Sample(Path,Noise,Reference,Positive,Negative,Grids,aSteps,aGuidance,Progress.Step);
   finally
    FreeAndNil(Progress);
   end;
  finally
   FreeAndNil(Model);
  end;
 finally
  FreeAndNil(Ops);
 end;

 result:=Decode(Path,Latents,Width,Height,aExecution);

end;

end.
