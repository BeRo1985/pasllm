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
unit PasLLM.Arch.Flux3Image.VAE;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.SafeTensors,PasLLM.Arch.StableDiffusion.VAE;

type { TPasLLMFlux3VAEDecoder }
     TPasLLMFlux3VAEDecoder=class
      private
       fDecoder:TPasLLMStableDiffusionVAEDecoder;
       fMean,fDeviation:TPasLLMFloatDynamicArray;
       procedure LoadStatistics(const aWeights:TPasLLMSafeTensorsCheckpoint;const aEpsilon:TPasLLMFloat);
      public
       constructor Create(const aCheckpoint:string;const aPool:TPasMP=nil;const aBackend:TPasLLMBackendGPU=nil);
       constructor CreateDiffusers(const aDirectory:string;const aPool:TPasMP=nil;const aBackend:TPasLLMBackendGPU=nil);
       destructor Destroy; override;
       // The packed token grid measures one sixteenth of the output image on both axes.
       function Decode(const aTokens:TPasLLMFloatDynamicArray;const aGridWidth,aGridHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function EncodeReference(const aRGB:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
     end;

implementation

uses SysUtils,Classes,Math,PasJSON,PasLLM.Image;

const LatentChannels=32;
      PackedChannels=LatentChannels*4;

procedure TPasLLMFlux3VAEDecoder.LoadStatistics(const aWeights:TPasLLMSafeTensorsCheckpoint;const aEpsilon:TPasLLMFloat);
var Index:TPasLLMInt32;

 function Statistic(const aName:string):TPasLLMFloatDynamicArray;
 var Tensor:TPasLLMSafeTensorsTensor;
 begin

  Tensor:=aWeights.Find('bn.'+aName);
  if (not assigned(Tensor)) or (length(Tensor.Shape)<>1) or (Tensor.Shape[0]<>PackedChannels) then begin
   raise EArgumentException.Create('Invalid FLUX 3 batch normalization statistic '+aName);
  end;
  result:=Tensor.ReadAsFloats;

 end;

begin

 if IsNan(aEpsilon) or IsInfinite(aEpsilon) or (aEpsilon<=0) then begin
  raise EArgumentException.Create('Invalid packed VAE batch normalization epsilon');
 end;
 fMean:=Statistic('running_mean');
 fDeviation:=Statistic('running_var');
 for Index:=0 to PackedChannels-1 do begin
  if IsNan(fMean[Index]) or IsInfinite(fMean[Index]) or IsNan(fDeviation[Index]) or
     IsInfinite(fDeviation[Index]) or (fDeviation[Index]<0.0) then begin
   raise EArgumentException.Create('Invalid packed VAE batch normalization values');
  end;
  fDeviation[Index]:=sqrt(fDeviation[Index]+aEpsilon);
 end;

end;

constructor TPasLLMFlux3VAEDecoder.Create(const aCheckpoint:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
var Weights:TPasLLMSafeTensorsCheckpoint;
    Channels:array[0..3] of TPasLLMInt32;
    Filter:TPasLLMSafeTensorsTensor;
    Index:TPasLLMInt32;
begin

 inherited Create;

 Weights:=TPasLLMSafeTensorsCheckpoint.Create(aCheckpoint);
 try
  LoadStatistics(Weights,1e-4);

  // Native checkpoint level zero is the final, highest-resolution decoder stage.
  for Index:=0 to high(Channels) do begin
   Filter:=Weights.Find('decoder.up.'+IntToStr(Index)+'.block.0.conv1.weight');
   if (not assigned(Filter)) or (length(Filter.Shape)<>4) or (Filter.Shape[0]<=0) or (Filter.Shape[0]>High(TPasLLMInt32)) then begin
    raise EArgumentException.Create('Invalid FLUX 3 VAE decoder stage');
   end;
   Channels[Index]:=Filter.Shape[0];
  end;
 finally
  FreeAndNil(Weights);
 end;

 fDecoder:=TPasLLMStableDiffusionVAEDecoder.CreateLDM(aCheckpoint,Channels,LatentChannels,2,32,aPool,aBackend);

end;

constructor TPasLLMFlux3VAEDecoder.CreateDiffusers(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
var Directory,FileName:string;
    Stream:TFileStream;
    Item:TPasJSONItem;
    Config:TPasJSONItemObject;
    Patch:TPasJSONItemArray;
    Epsilon:TPasLLMFloat;
    Weights:TPasLLMSafeTensorsCheckpoint;
begin

 inherited Create;

 Directory:=IncludeTrailingPathDelimiter(aDirectory);
 Stream:=TFileStream.Create(Directory+'config.json',fmOpenRead or fmShareDenyWrite);
 try
  Item:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Item as TPasJSONItemObject;
   Patch:=Config.Properties['patch_size'] as TPasJSONItemArray;
   if (TPasJSON.GetString(Config.Properties['_class_name'])<>'AutoencoderKLFlux2') or (not assigned(Patch)) or
      (Patch.Count<>2) or (TPasJSON.GetInt64(Patch[0])<>2) or (TPasJSON.GetInt64(Patch[1])<>2) then begin
    raise EReadError.Create('Expected a 2x2 packed AutoencoderKLFlux2');
   end;
   Epsilon:=TPasJSON.GetNumber(Config.Properties['batch_norm_eps'],1e-4);
  finally
   FreeAndNil(Item);
  end;
 finally
  FreeAndNil(Stream);
 end;

 FileName:=Directory+'diffusion_pytorch_model.safetensors';
 if not FileExists(FileName) then begin
  FileName:=FileName+'.index.json';
 end;
 Weights:=TPasLLMSafeTensorsCheckpoint.Create(FileName);
 try
  LoadStatistics(Weights,Epsilon);
 finally
  FreeAndNil(Weights);
 end;

 fDecoder:=TPasLLMStableDiffusionVAEDecoder.Create(aDirectory,aPool,aBackend);
 if (fDecoder.LatentChannels<>LatentChannels) or (fDecoder.ScaleFactor<>8) then begin
  raise EReadError.Create('Expected 32 unpacked channels and an eightfold image decoder');
 end;

end;

destructor TPasLLMFlux3VAEDecoder.Destroy;
begin
 FreeAndNil(fDecoder);
 inherited Destroy;
end;

function TPasLLMFlux3VAEDecoder.EncodeReference(const aRGB:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Moments:TPasLLMFloatDynamicArray;
    Row,Column,Width,Height,Channel,DY,DX,PackedChannel:TPasLLMInt32;
    Source,Target:TPasLLMSizeInt;
begin

 if ((aWidth mod 16)<>0) or ((aHeight mod 16)<>0) or
    (length(aRGB)<>PasLLMImageValueCount(aWidth,aHeight,3,SizeOf(TPasLLMFloat))) then begin
  raise EArgumentException.Create('Invalid FLUX 3 reference image dimensions');
 end;
 Width:=aWidth div 16;
 Height:=aHeight div 16;
 Moments:=fDecoder.EncodeLDMMoments(aRGB,aWidth,aHeight);

 // Pack the posterior means by channel and then by location inside each 2x2 patch.
 result:=nil;
 SetLength(result,PasLLMImageValueCount(Width,Height,PackedChannels,SizeOf(TPasLLMFloat)));
 for Row:=0 to Height-1 do begin
  for Column:=0 to Width-1 do begin
   Target:=((TPasLLMSizeInt(Row)*Width)+Column)*PackedChannels;
   for DY:=0 to 1 do begin
    for DX:=0 to 1 do begin
     Source:=((((TPasLLMSizeInt(2*Row)+DY)*(2*Width))+(2*Column))+DX)*(LatentChannels*2);
     for Channel:=0 to LatentChannels-1 do begin
      PackedChannel:=(Channel*4)+(2*DY)+DX;
      result[Target+PackedChannel]:=(Moments[Source+Channel]-fMean[PackedChannel])/fDeviation[PackedChannel];
     end;
    end;
   end;
  end;
 end;

end;

function TPasLLMFlux3VAEDecoder.Decode(const aTokens:TPasLLMFloatDynamicArray;const aGridWidth,aGridHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Spatial:TPasLLMFloatDynamicArray;
    Row,Column,Channel,DY,DX,PackedChannel:TPasLLMInt32;
    Source,Target:TPasLLMSizeInt;
begin

 if (aGridWidth>High(TPasLLMInt32) div 16) or (aGridHeight>High(TPasLLMInt32) div 16) or
    (length(aTokens)<>PasLLMImageValueCount(aGridWidth,aGridHeight,PackedChannels,SizeOf(TPasLLMFloat))) then begin
  raise EArgumentException.Create('Invalid FLUX 3 packed latent grid');
 end;

 // Undo batch normalization in packed channel order and scatter each 2x2 latent patch.
 SetLength(Spatial,length(aTokens));
 for Row:=0 to aGridHeight-1 do begin
  for Column:=0 to aGridWidth-1 do begin
   Source:=((TPasLLMSizeInt(Row)*aGridWidth)+Column)*PackedChannels;
   for DY:=0 to 1 do begin
    for DX:=0 to 1 do begin
     Target:=(((TPasLLMSizeInt((2*Row)+DY)*(2*aGridWidth))+(2*Column))+DX)*LatentChannels;
     for Channel:=0 to LatentChannels-1 do begin
      PackedChannel:=(Channel*4)+(2*DY)+DX;
      Spatial[Target+Channel]:=(aTokens[Source+PackedChannel]*fDeviation[PackedChannel])+fMean[PackedChannel];
     end;
    end;
   end;
  end;
 end;

 result:=fDecoder.Decode(Spatial,2*aGridWidth,2*aGridHeight);

end;

end.
