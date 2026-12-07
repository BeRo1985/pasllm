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
unit PasLLM.Arch.Flux3Image.Pipeline;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image,PasLLM.Image.Qwen3,PasLLM.Arch.Flux3Image;

type TPasLLMFlux3ImageVariant=(KleinBase,Klein);
     TPasLLMFlux3ImageRequest=record
      Directory:string;
      // Optional paths for sharing one Qwen3-VL and autoencoder across several DiT repositories.
      TextEncoderDirectory,AutoencoderFile:string;
      UpsamplerDirectory:string;
      Variant:TPasLLMFlux3ImageVariant;
      Prompt:TPasLLMUTF8String;
      // Optional list of BFL box annotations in normalized [y_min,x_min,y_max,x_max] coordinates.
      BoxesJSON:TPasLLMUTF8String;
      // Zero selects the first reference canvas in that dimension, or 1024 for a text prompt.
      Width,Height,Steps:TPasLLMInt32;
      Guidance,Alpha:TPasLLMFloat;
      Seed:TPasLLMUInt64;
      InitialNoise:TPasLLMFloatDynamicArray;
      References:TPasLLMImageLayers;
      // Packed VAE tokens with scaled image coordinates and a negative fourth axis per reference.
      PreparedReference:TPasLLMFlux3Tokens;
      class function Defaults(const aDirectory:string;const aVariant:TPasLLMFlux3ImageVariant):TPasLLMFlux3ImageRequest; static;
     end;

function PasLLMGenerateFlux3Image(const aRequest:TPasLLMFlux3ImageRequest;const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;
function Flux3LayoutCaption(const aPrompt,aBoxesJSON:TPasLLMUTF8String):TPasLLMUTF8String;
function Flux3EncodePrompt(const aEncoder:TPasLLMImageQwen3;const aPrompt:TPasLLMUTF8String):TPasLLMFlux3Tokens;

implementation

uses SysUtils,Math,PUCU,PasJSON,PasLLM.SafeTensors,PasLLM.Arch.ACEStep.VAE,PasLLM.Arch.ACEStep.Condition.Layers,
     PasLLM.Arch.ACEStep.Condition.GPU,PasLLM.Arch.Flux3Image.VAE,PasLLM.Arch.Flux3Image.Reference,PasLLM.Arch.Flux3Image.Prompt,
     PasLLM.Arch.Flux3Image.Quant;

class function TPasLLMFlux3ImageRequest.Defaults(const aDirectory:string;const aVariant:TPasLLMFlux3ImageVariant):TPasLLMFlux3ImageRequest;
begin

 result:=Default(TPasLLMFlux3ImageRequest);
 result.Directory:=aDirectory;
 result.Variant:=aVariant;
 result.Alpha:=16.0;
 result.Seed:=42;
 if aVariant=TPasLLMFlux3ImageVariant.Klein then begin
  result.Guidance:=1.0;
  result.Steps:=16;
 end else begin
  result.Guidance:=4.0;
  result.Steps:=50;
 end;

end;

function Flux3LayoutCaption(const aPrompt,aBoxesJSON:TPasLLMUTF8String):TPasLLMUTF8String;
var Document:TPasJSONItem;
    Rows:TPasJSONItemArray;
    Row:TPasJSONItemObject;
    Index:TPasLLMInt32;
    ID,Box,Source,Target:TPasLLMUTF8String;

 function Grid(const aName:string):TPasLLMUTF8String;
 var Item:TPasJSONItem;
     Values:TPasJSONItemArray;
     Axis:TPasLLMInt32;
     Number:TPasLLMDouble;
     GridText:TPasLLMUTF8String;
 begin

  Item:=Row.Properties[aName];
  if (not assigned(Item)) or (Item is TPasJSONItemNull) then begin
   result:='null';
   exit;
  end;
  if (not (Item is TPasJSONItemArray)) or (TPasJSONItemArray(Item).Count<>4) then begin
   raise EPasLLMImage.Create('Expected four normalized coordinates for FLUX 3 '+aName);
  end;

  Values:=TPasJSONItemArray(Item);
  GridText:='[';
  for Axis:=0 to 3 do begin
   if not (Values.Items[Axis] is TPasJSONItemNumber) then begin
    raise EPasLLMImage.Create('Expected numeric FLUX 3 box coordinate');
   end;
   Number:=TPasJSON.GetNumber(Values.Items[Axis]);
   if IsNan(Number) or IsInfinite(Number) then begin
    raise EPasLLMImage.Create('Expected finite FLUX 3 box coordinate');
   end;
   if Axis>0 then begin
    GridText:=GridText+', ';
   end;
   GridText:=GridText+IntToStr(round(Max(0.0,Min(1.0,Number))*1000.0));
  end;
  result:=GridText+']';

 end;

begin

 result:=aPrompt;
 if aBoxesJSON='' then begin
  exit;
 end;
 Document:=TPasJSON.Parse(aBoxesJSON,[],TPasJSONEncoding.UTF8);
 try
  if not (Document is TPasJSONItemArray) then begin
   raise EPasLLMImage.Create('Expected a JSON array of FLUX 3 layout boxes');
  end;
  Rows:=TPasJSONItemArray(Document);
  if Rows.Count=0 then begin
   exit;
  end;

  // Match the publisher's ordinary json.dumps spacing, field order and 0–1000 canvas.
  result:=PUCUUTF8TrimRight(aPrompt)+' [';
  for Index:=0 to Rows.Count-1 do begin
   if not (Rows.Items[Index] is TPasJSONItemObject) then begin
    raise EPasLLMImage.Create('Expected a FLUX 3 box object');
   end;
   Row:=TPasJSONItemObject(Rows.Items[Index]);
   ID:=TPasJSON.GetString(Row.Properties['id']);
   if ID='' then begin
    ID:='obj_'+IntToStr(Index+1);
   end;
   if Index>0 then begin
    result:=result+', ';
   end;
   result:=result+'{"id": '+TPasLLMSafeTensors.QuoteJSONString(ID);

   Box:=Grid('bbox');
   if Box<>'null' then begin
    result:=result+', "bbox": '+Box;
   end else begin
    Source:=Grid('src_bbox');
    Target:=Grid('tgt_bbox');
    if (Source='null') and (Target='null') then begin
     raise EPasLLMImage.Create('FLUX 3 layout row needs bbox, src_bbox or tgt_bbox');
    end;
    result:=result+', "from": '+TPasLLMSafeTensors.QuoteJSONString(TPasJSON.GetString(Row.Properties['from']))+
            ', "src_bbox": '+Source+', "tgt_bbox": '+Target;
   end;
   result:=result+', "desc": '+TPasLLMSafeTensors.QuoteJSONString(TPasJSON.GetString(Row.Properties['desc']))+'}';
  end;
  result:=result+']';
 finally
  FreeAndNil(Document);
 end;

end;

// The publisher starts Euler integration in float32 with already rounded bfloat16 values.
procedure RoundToBFloat16(var aValues:TPasLLMFloatDynamicArray);
var Index:TPasLLMSizeInt;
begin

 for Index:=0 to length(aValues)-1 do begin
  aValues[Index]:=Flux3BFloat16(aValues[Index]);
 end;

end;

function Flux3EncodePrompt(const aEncoder:TPasLLMImageQwen3;const aPrompt:TPasLLMUTF8String):TPasLLMFlux3Tokens;
const OutputLayers:array[0..7] of TPasLLMInt32=(4,8,12,16,20,24,28,32);
var IDs,Mask:TPasLLMInt32DynamicArray;
    Count,Padded,Index,PaddingID:TPasLLMInt32;
begin

 // The text model masks the right padding. The DiT consumes all padded output rows.
 IDs:=aEncoder.PromptIDs(aPrompt,4096);
 Count:=length(IDs);
 Padded:=Min(4096,((Count+79) div 80)*80);
 PaddingID:=aEncoder.Tokenizer.Vocabulary.Token('<|endoftext|>');
 SetLength(IDs,Padded);
 SetLength(Mask,Padded);
 for Index:=0 to Count-1 do begin
  Mask[Index]:=1;
 end;
 for Index:=Count to Padded-1 do begin
  IDs[Index]:=PaddingID;
 end;

 result.Values:=aEncoder.Hidden(IDs,OutputLayers,Mask);
 RoundToBFloat16(result.Values);
 result.IDs:=Flux3TextIDs(Padded);

end;

function EncodeReferences(const aImages:TPasLLMImageLayers;const aFile:string;const aExecution:TPasLLMImageExecution):TPasLLMFlux3Tokens;
var Encoder:TPasLLMFlux3VAEDecoder;
    Prepared:TPasLLMImagePixels;
    Index,Channel:TPasLLMInt32;
    Pixel:TPasLLMSizeInt;
    Values,IDs,RGB:TPasLLMFloatDynamicArray;
begin

 result:=Default(TPasLLMFlux3Tokens);
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.ReferenceEncoder,0,length(aImages));
 Encoder:=TPasLLMFlux3VAEDecoder.Create(aFile,aExecution.Pool,aExecution.Decoder);
 try
  for Index:=0 to length(aImages)-1 do begin
   Prepared:=Flux3PrepareReference(aImages[Index],length(aImages)>1);
   SetLength(RGB,PasLLMImageValueCount(Prepared.Width,Prepared.Height,3,SizeOf(TPasLLMFloat)));
   for Pixel:=0 to (length(RGB) div 3)-1 do begin
    for Channel:=0 to 2 do begin
     RGB[Pixel*3+Channel]:=(Prepared.RGBA[Pixel*4+Channel]/127.5)-1.0;
    end;
   end;

   Values:=Encoder.EncodeReference(RGB,Prepared.Width,Prepared.Height);
   IDs:=Flux3ImageIDs(Prepared.Height div 16,Prepared.Width div 16,Index);
   result.Values:=Concat(result.Values,Values);
   result.IDs:=Concat(result.IDs,IDs);
   PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.ReferenceEncoder,Index+1,length(aImages));
  end;
 finally
  FreeAndNil(Encoder);
 end;

end;

function PasLLMGenerateFlux3Image(const aRequest:TPasLLMFlux3ImageRequest;const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;
var Path,SharedPath,Parent,TextPath,TokenizerFile,AutoencoderFile:string;
    Caption:TPasLLMUTF8String;
    Width,Height,Prompts,PixelWidth,PixelHeight,Row:TPasLLMInt32;
    Count,Offset,RowBytes:TPasLLMSizeInt;
    Canvas:TPasLLMFlux3Canvas;
    Crop:boolean;
    Seed:TPasLLMUInt64;
    Encoder:TPasLLMImageQwen3;
    Positive,Empty,Image,Reference:TPasLLMFlux3Tokens;
    Layers:TPasLLMCondLayers;
    Model:TPasLLMFlux3DiT;
    Decoder:TPasLLMFlux3VAEDecoder;
    Latents,RGB:TPasLLMFloatDynamicArray;
begin

 if (aRequest.Width<0) or (aRequest.Height<0) or ((aRequest.Width mod 16)<>0) or ((aRequest.Height mod 16)<>0) or (aRequest.Steps<1) or
    IsNan(aRequest.Alpha) or IsInfinite(aRequest.Alpha) or (aRequest.Alpha<=0) or
    IsNan(aRequest.Guidance) or IsInfinite(aRequest.Guidance) or
    ((aRequest.Variant=TPasLLMFlux3ImageVariant.Klein) and (aRequest.Guidance<>1.0)) then begin
  raise EPasLLMImage.Create('Invalid FLUX 3 dimensions or sampling settings');
 end;
 // A single edit with implicit dimensions returns only the fitted content inside the padded canvas.
 Canvas:=Default(TPasLLMFlux3Canvas);
 Canvas.Width:=1024;
 Canvas.Height:=1024;
 PixelWidth:=aRequest.Width;
 PixelHeight:=aRequest.Height;
 Crop:=(length(aRequest.References)=1) and (PixelWidth=0) and (PixelHeight=0);
 if ((PixelWidth=0) or (PixelHeight=0)) and (length(aRequest.References)>0) then begin
  Canvas:=Flux3ReferenceCanvas(aRequest.References[0],length(aRequest.References)>1);
 end;
 if PixelWidth=0 then begin
  PixelWidth:=Canvas.Width;
 end;
 if PixelHeight=0 then begin
  PixelHeight:=Canvas.Height;
 end;
 PasLLMImageValueCount(PixelWidth,PixelHeight,4,1);
 Width:=PixelWidth div 16;
 Height:=PixelHeight div 16;
 Count:=PasLLMImageValueCount(Width,Height,128,SizeOf(TPasLLMFloat));
 if assigned(aRequest.InitialNoise) and (length(aRequest.InitialNoise)<>Count) then begin
  raise EPasLLMImage.Create('FLUX 3 initial noise must be a packed HWC latent grid');
 end;
 if ((length(aRequest.PreparedReference.IDs) mod 4)<>0) or
    (length(aRequest.PreparedReference.Values)<>(TPasLLMInt64(length(aRequest.PreparedReference.IDs)) div 4)*128) then begin
  raise EPasLLMImage.Create('Invalid FLUX 3 prepared reference dimensions');
 end;
 if (length(aRequest.References)>10) or ((length(aRequest.References)>0) and (length(aRequest.PreparedReference.Values)>0)) then begin
  raise EPasLLMImage.Create('FLUX 3 accepts up to ten reference images or a prepared reference sequence');
 end;

 Path:=IncludeTrailingPathDelimiter(aRequest.Directory);
 SharedPath:=Path;
 Parent:=ExtractFileDir(ExcludeTrailingPathDelimiter(ExpandFileName(Path)));
 if SameText(ExtractFileName(Parent),'variants') then begin
  SharedPath:=IncludeTrailingPathDelimiter(ExtractFileDir(Parent));
 end;
 TextPath:=aRequest.TextEncoderDirectory;
 if TextPath='' then begin
  TextPath:=Path+'text_encoder';
  if not DirectoryExists(TextPath) then begin
   TextPath:=SharedPath+'text_encoder';
  end;
 end;
 AutoencoderFile:=aRequest.AutoencoderFile;
 if AutoencoderFile='' then begin
  AutoencoderFile:=Path+'ae.safetensors';
  if not FileExists(AutoencoderFile) then begin
   AutoencoderFile:=SharedPath+'ae.safetensors';
  end;
 end;
 TokenizerFile:=IncludeTrailingPathDelimiter(TextPath)+'tokenizer.json';
 if not FileExists(TokenizerFile) then begin
  TokenizerFile:=Path+'tokenizer'+PathDelim+'tokenizer.json';
 end;
 if not FileExists(TokenizerFile) then begin
  TokenizerFile:=SharedPath+'tokenizer'+PathDelim+'tokenizer.json';
 end;
 Prompts:=1+ord(aRequest.Variant=TPasLLMFlux3ImageVariant.KleinBase);
 Caption:=Flux3LayoutCaption(aRequest.Prompt,aRequest.BoxesJSON);
 if aRequest.UpsamplerDirectory<>'' then begin
  if length(aRequest.PreparedReference.Values)<>0 then begin
   raise EPasLLMImage.Create('FLUX 3 prompt expansion requires raw reference images');
  end;
  Caption:=Flux3ExpandPrompt(aRequest.UpsamplerDirectory,Caption,aRequest.References,aExecution,aRequest.BoxesJSON<>'');
 end;
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,0,Prompts);
 Encoder:=TPasLLMImageQwen3.Create(TextPath,TokenizerFile,aExecution.Pool,aExecution.TextEncoder);
 try
  Positive:=Flux3EncodePrompt(Encoder,Caption);
  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,1,Prompts);
  if Prompts=2 then begin
   Empty:=Flux3EncodePrompt(Encoder,'');
   PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,2,Prompts);
  end else begin
   Empty:=Default(TPasLLMFlux3Tokens);
  end;
 finally
  FreeAndNil(Encoder);
 end;

 if assigned(aRequest.InitialNoise) then begin
  Image.Values:=copy(aRequest.InitialNoise);
 end else begin
  SetLength(Image.Values,Count);
  Seed:=aRequest.Seed;
  PasLLMFillNormalNoise(Image.Values,Seed);
 end;
 RoundToBFloat16(Image.Values);
 Image.IDs:=Flux3ImageIDs(Height,Width);

 if length(aRequest.References)>0 then begin
  Reference:=EncodeReferences(aRequest.References,AutoencoderFile,aExecution);
 end else begin
  Reference.IDs:=aRequest.PreparedReference.IDs;
  Reference.Values:=copy(aRequest.PreparedReference.Values);
 end;
 RoundToBFloat16(Reference.Values);

 if assigned(aExecution.Denoiser) then begin
  Layers:=TPasLLMCondLayersGPU.Create(aExecution.Denoiser,aExecution.Pool);
 end else begin
  Layers:=TPasLLMCondLayers.Create(aExecution.Pool);
 end;
 try
  Model:=TPasLLMFlux3DiT.Create(Path,Layers);
  try
   if Model.FlowMap<>(aRequest.Variant=TPasLLMFlux3ImageVariant.Klein) then begin
    raise EPasLLMImage.Create('FLUX 3 checkpoint differs from requested Klein variant');
   end;
   Latents:=Model.Denoise(Image,Reference,Positive,Empty,aRequest.Steps,aRequest.Guidance,aRequest.Alpha,aExecution.Progress);
  finally
   FreeAndNil(Model);
  end;
 finally
  FreeAndNil(Layers);
 end;

 Image.Values:=nil;
 Reference.Values:=nil;
 Positive.Values:=nil;
 Empty.Values:=nil;
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,0,1);
 Decoder:=TPasLLMFlux3VAEDecoder.Create(AutoencoderFile,aExecution.Pool,aExecution.Decoder);
 try
  RGB:=Decoder.Decode(Latents,Width,Height);
 finally
  FreeAndNil(Decoder);
 end;
 result:=TPasLLMImagePixels.FromDecoder(RGB,PixelWidth,PixelHeight,3,true);
 if Crop and ((Canvas.FitWidth<>PixelWidth) or (Canvas.FitHeight<>PixelHeight)) then begin
  RowBytes:=TPasLLMSizeInt(Canvas.FitWidth)*4;
  for Row:=0 to Canvas.FitHeight-1 do begin
   Offset:=((TPasLLMSizeInt(Row+Canvas.Top)*PixelWidth)+Canvas.Left)*4;
   Move(result.RGBA[Offset],result.RGBA[TPasLLMSizeInt(Row)*RowBytes],RowBytes);
   Move(result.RGBA16[Offset],result.RGBA16[TPasLLMSizeInt(Row)*RowBytes],RowBytes*SizeOf(TPasLLMUInt16));
  end;
  result.Width:=Canvas.FitWidth;
  result.Height:=Canvas.FitHeight;
  SetLength(result.RGBA,RowBytes*result.Height);
  SetLength(result.RGBA16,RowBytes*result.Height);
 end;
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,1,1);

end;

end.
