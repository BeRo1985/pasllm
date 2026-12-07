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
unit PasLLM.Arch.MiniMaxMusic3.Vocoder;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.Vulkan;

// Decode 128-row latent windows to a planar 44.1 kHz stereo waveform.
function PasLLMMiniMaxDecode(const aRoot:string;const aChunks:TPasLLMFloatDynamicArrayDynamicArray;
                             const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                             const aProgress:TPasLLMCountProgress):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Math,PasLLM.Backend,PasLLM.Arch.ACEStep.VAE.Layers,PasLLM.Arch.ACEStep.VAE.GPU;

const ChannelWidth=64;
      Hop=512;
      CropLeft=86;
      CropRight=258;
      TileSize=128;
      // The initial convolution and the four upsampling stages see fewer than 16 latent neighbors on either side.
      TileContext=16;
      StageCount=4;
      Strides:array[0..StageCount-1] of TPasLLMInt32=
       (
        8,
        8,
        4,
        2
       );
      Dilations:array[0..2] of TPasLLMInt32=
       (
        1,
        3,
        9
       );

// Decode one channel and preserve the skip connection through each dilated residual unit.
function DecodeChannel(const aLayers:TPasLLMVAELayers;const aInput:TPasLLMFloatDynamicArray;
                       var aCompleted:TPasLLMInt32;const aTotal:TPasLLMInt32;
                       const aProgress:TPasLLMCountProgress):TPasLLMFloatDynamicArray;
var Value,Skip:TPasLLMVAEPlane;
    Stage,UnitIndex,Stride:TPasLLMInt32;
    Block,Prefix:string;
begin

 // Project the channel's latent rows to the initial feature plane.
 Value:=aLayers.Plane(aInput,ChannelWidth);
 Value:=aLayers.Conv('dec_in_proj',Value,1024,1,1,1);
 Value:=aLayers.Conv('conv_in',Value,1536,7,1,1);
 aLayers.Keep(Value.Data.Device,nil);

 // Each upsampler halves the channel count before its three residual blocks.
 for Stage:=0 to StageCount-1 do begin

  Stride:=Strides[Stage];
  Block:=('blocks.'+IntToStr(Stage))+'.';
  Value:=aLayers.Snake(Block+'snake1',Value);
  aLayers.Keep(Value.Data.Device,nil);
  Value:=aLayers.Conv(Block+'conv_t1',Value,Value.Channels div 2,2*Stride,Stride,1,true);
  aLayers.Keep(Value.Data.Device,nil);

  // Keep the upsampled features alive through both convolutions of each residual unit.
  for UnitIndex:=0 to length(Dilations)-1 do begin

   Prefix:=((Block+'res_unit')+IntToStr(UnitIndex+1))+'.';
   Skip:=Value;

   Value:=aLayers.Snake(Prefix+'snake1',Value);
   aLayers.Keep(Value.Data.Device,Skip.Data.Device);
   Value:=aLayers.Conv(Prefix+'conv1',Value,Skip.Channels,7,1,Dilations[UnitIndex]);
   aLayers.Keep(Value.Data.Device,Skip.Data.Device);

   Value:=aLayers.Snake(Prefix+'snake2',Value);
   aLayers.Keep(Value.Data.Device,Skip.Data.Device);
   Value:=aLayers.Conv(Prefix+'conv2',Value,Skip.Channels,1,1,1);
   aLayers.Keep(Value.Data.Device,Skip.Data.Device);

   Value:=aLayers.Add(Prefix,Value,Skip);
   Skip:=Default(TPasLLMVAEPlane);
   aLayers.Keep(Value.Data.Device,nil);

  end;

  // Report completed stages so callers can cancel during a large diffusion window.
  inc(aCompleted);
  if assigned(aProgress) then begin
   aProgress(aCompleted,aTotal);
  end;

 end;

 // The output convolution produces one waveform for this half of the 128 latent channels.
 Value:=aLayers.Snake('snake_out',Value);
 aLayers.Keep(Value.Data.Device,nil);
 Value:=aLayers.Conv('conv_out',Value,1,7,1,1);
 result:=Value.Data.Expand;
 aLayers.Keep(nil,nil);

end;

// Select the retained latent interval of one overlapping diffusion window.
procedure WindowBounds(const aFrames,aIndex,aCount:TPasLLMInt32;out aFirst,aLimit:TPasLLMInt32);
begin

 aFirst:=0;
 aLimit:=aFrames;

 if aIndex>0 then begin
  aFirst:=CropLeft;
 end;

 if (aIndex+1)<aCount then begin
  dec(aLimit,CropRight);
 end;

 if aFirst>=aLimit then begin
  raise EArgumentException.Create('MiniMax Music 3 vocoder window is too short for its overlap');
 end;

end;

// Decode bounded tiles from both folded channels, then join the kept parts in planar stereo order.
function PasLLMMiniMaxDecode(const aRoot:string;const aChunks:TPasLLMFloatDynamicArrayDynamicArray;
                             const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                             const aProgress:TPasLLMCountProgress):TPasLLMFloatDynamicArray;
var Layers:TPasLLMVAELayers;
    Chunk,Tile,Audio:TPasLLMFloatDynamicArray;
    Weights:string;
    Window,Frames,First,Limit,Start,Stop,Left,Right,Width,Channel,Row,Sample,Done,Total:TPasLLMInt32;
    FrameOffset,Destination:TPasLLMSizeInt;
    SampleCount,StageTotal:TPasLLMInt64;
begin

 result:=nil;
 if (length(aChunks)=0) or (TPasLLMInt64(length(aChunks))>high(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid MiniMax Music 3 vocoder window count');
 end;

 // Count only the audio retained by the asymmetric overlap crop.
 StageTotal:=0;
 SampleCount:=0;
 for Window:=0 to length(aChunks)-1 do begin

  Frames:=VAEFrameCount(length(aChunks[Window]),2*ChannelWidth);
  WindowBounds(Frames,Window,length(aChunks),First,Limit);
  inc(SampleCount,TPasLLMInt64(Limit-First)*Hop);
  inc(StageTotal,((((Limit-First)-1) div TileSize)+1)*(2*StageCount));

  if SampleCount>(high(TPasLLMSizeInt) div (2*SizeOf(TPasLLMFloat))) then begin
   raise EArgumentException.Create('MiniMax Music 3 waveform exceeds the addressable size');
  end;
  if StageTotal>high(TPasLLMInt32) then begin
   raise EArgumentException.Create('MiniMax Music 3 vocoder exceeds the progress range');
  end;

 end;

 Total:=TPasLLMInt32(StageTotal);

 // Select the execution backend for every learned convolution and residual block.
 Weights:=((IncludeTrailingPathDelimiter(aRoot)+'vocoder')+PathDelim)+'diffusion_pytorch_model.safetensors';
 if assigned(aGPU) then begin
  Layers:=TPasLLMVAELayersGPU.Create(Weights,TPasLLMVAEPrecision.ReferenceFP32,aPool,aGPU,false,
                                    TPasLLMOffload.AllLayers,TPasLLMVAELayout.MiniMaxMusic3);
 end else begin
  Layers:=TPasLLMVAELayers.Create(Weights,TPasLLMVAEPrecision.ReferenceFP32,aPool,0,TPasLLMVAELayout.MiniMaxMusic3);
 end;

 try

  Done:=0;
  FrameOffset:=0;
  SetLength(result,TPasLLMSizeInt(SampleCount)*2);

  // Write each retained window after its predecessor within both output channels.
  for Window:=0 to length(aChunks)-1 do begin

   Chunk:=aChunks[Window];
   Frames:=VAEFrameCount(length(Chunk),2*ChannelWidth);
   WindowBounds(Frames,Window,length(aChunks),First,Limit);
   Start:=First;

   while Start<Limit do begin

    // Clamp the convolution context to the current diffusion window on both sides.
    Stop:=Start+min(Limit-Start,TileSize);
    Left:=max(0,Start-TileContext);
    Right:=Stop+min(Frames-Stop,TileContext);
    Width:=Right-Left;
    SetLength(Tile,ChannelWidth*Width);

    for Channel:=0 to 1 do begin

     // Each stereo channel owns 64 contiguous rows of the channel-major latent plane.
     for Row:=0 to ChannelWidth-1 do begin
      Move(Chunk[(((Channel*ChannelWidth)+Row)*TPasLLMSizeInt(Frames))+Left],
           Tile[Row*Width],Width*SizeOf(TPasLLMFloat));
     end;

     // Apply the output nonlinearity only to the samples retained from this tile.
     Audio:=DecodeChannel(Layers,Tile,Done,Total,aProgress);
     Destination:=(TPasLLMSizeInt(Channel*SampleCount)+FrameOffset)+(TPasLLMSizeInt(Start-First)*Hop);
     for Sample:=0 to ((Stop-Start)*Hop)-1 do begin
      result[Destination+Sample]:=tanh(Audio[((Start-Left)*Hop)+Sample]);
     end;

    end;

    Start:=Stop;

   end;

   inc(FrameOffset,TPasLLMSizeInt(Limit-First)*Hop);

  end;

 finally
  FreeAndNil(Layers);
 end;

end;

end.
