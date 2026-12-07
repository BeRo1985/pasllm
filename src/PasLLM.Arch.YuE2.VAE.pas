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
unit PasLLM.Arch.YuE2.VAE;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Arch.ACEStep.VAE.Layers;

type TPasLLMYuE2Progress=procedure(const aCompleted,aTotal:TPasLLMInt32) of object;

// Accept the frame-major latent layout saved by YuE2 and return planar stereo samples.
function PasLLMYuE2Decode(const aLayers:TPasLLMVAELayers;const aLatents:TPasLLMFloatDynamicArray;
                          const aProgress:TPasLLMYuE2Progress=nil):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Math;

// Decode a latent tile into overlapping stereo samples.
function DecodeTile(const aLayers:TPasLLMVAELayers;const aInput:TPasLLMVAEPlane):TPasLLMVAEPlane;
// Stage strides, channel widths and residual dilations of the VAE.
const StageCount=6;
      Strides:array[0..StageCount-1] of TPasLLMInt32=
       (
        6,
        5,
        4,
        4,
        2,
        2
       );
      WidthCount=6;
      Widths:array[0..WidthCount-1] of TPasLLMInt32=
       (
        1024,
        512,
        256,
        128,
        64,
        64
       );
      DilationCount=3;
      Dilations:array[0..DilationCount-1] of TPasLLMInt32=
       (
        1,
        3,
        9
       );
var Stage,UnitIndex:TPasLLMInt32;
    Block,Prefix:string;
    Value,Skip:TPasLLMVAEPlane;
begin

 // Expand the latent channels before the six upsampling stages.
 aLayers.SelectStage(-1,length(Strides));
 Value:=aLayers.Conv('decoder.layers.0',aInput,2048,7,1,1);

 for Stage:=0 to length(Strides)-1 do begin

  aLayers.SelectStage(Stage,length(Strides));
  Block:=('decoder.layers.'+IntToStr(Stage+1))+'.layers.';
  Value:=aLayers.Snake(Block+'0',Value);
  aLayers.Keep(Value.Data.Device,nil);
  Value:=aLayers.Conv(Block+'1',Value,Widths[Stage],2*Strides[Stage],Strides[Stage],1,true);
  aLayers.Keep(Value.Data.Device,nil);

  // Run the three dilated residual units, retaining the skip plane on its backend.
  for UnitIndex:=0 to length(Dilations)-1 do begin
   Prefix:=(Block+IntToStr(UnitIndex+2))+'.layers.';
   Skip:=Value;
   Value:=aLayers.Snake(Prefix+'0',Value);
   aLayers.Keep(Value.Data.Device,Skip.Data.Device);
   Value:=aLayers.Conv(Prefix+'1',Value,Skip.Channels,7,1,Dilations[UnitIndex]);
   aLayers.Keep(Value.Data.Device,Skip.Data.Device);
   Value:=aLayers.Snake(Prefix+'2',Value);
   aLayers.Keep(Value.Data.Device,Skip.Data.Device);
   Value:=aLayers.Conv(Prefix+'3',Value,Skip.Channels,1,1,1);
   aLayers.Keep(Value.Data.Device,Skip.Data.Device);
   Value:=aLayers.Add(Prefix,Value,Skip);
   Skip:=Default(TPasLLMVAEPlane);
   aLayers.Keep(Value.Data.Device,nil);
  end;

 end;

 // The standard decoder ends in a bias-free stereo convolution.
 aLayers.SelectStage(-1,length(Strides));
 Value:=aLayers.Snake('decoder.layers.7',Value);
 aLayers.Keep(Value.Data.Device,nil);
 result:=aLayers.Conv('decoder.layers.8',Value,2,7,1,1);
 aLayers.Keep(result.Data.Device,nil);

end;

// Decode the latent sequence and join the stereo output tiles.
function PasLLMYuE2Decode(const aLayers:TPasLLMVAELayers;const aLatents:TPasLLMFloatDynamicArray;
                          const aProgress:TPasLLMYuE2Progress):TPasLLMFloatDynamicArray;
// Latent channels in each audio frame.
const Channels=64;
      SamplesPerFrame=1920;
      Core=128;
      Halo=16;
var Frames,Samples,Start,Stop,Left,Right,Count,Frame,Channel,Offset:TPasLLMInt32;
    Tile,Audio:TPasLLMFloatDynamicArray;
    Plane:TPasLLMVAEPlane;
begin

 // The odd-stride transpose convolution shortens the final waveform by 64 samples.
 result:=nil;
 Frames:=VAEFrameCount(length(aLatents),Channels);

 if (not assigned(aLayers)) or (Frames>(high(TPasLLMInt32) div SamplesPerFrame)) then begin
  raise EArgumentException.Create('Invalid YuE2 decoder input');
 end;

 Samples:=(Frames*SamplesPerFrame)-64;

 if (TPasLLMInt64(Samples)*2)>(high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)) then begin
  raise EArgumentException.Create('YuE2 stereo output exceeds the addressable size');
 end;

 SetLength(result,TPasLLMSizeInt(Samples)*2);

 // Decode overlapping tiles, copying only samples whose dependencies are fully available.
 Start:=0;

 while Start<Frames do begin

  Stop:=min(Frames,Start+Core);
  Left:=max(0,Start-Halo);
  Right:=min(Frames,Stop+Halo);
  SetLength(Tile,(Right-Left)*Channels);

  for Frame:=Left to Right-1 do begin
   for Channel:=0 to Channels-1 do begin
    Tile[(Channel*(Right-Left))+(Frame-Left)]:=aLatents[(Frame*Channels)+Channel];
   end;
  end;

  // Download the finished tile before releasing its device storage.
  try

   Plane:=DecodeTile(aLayers,aLayers.Plane(Tile,Channels));
   Audio:=Plane.Data.Expand;
   Offset:=(Start-Left)*SamplesPerFrame;
   Count:=min(Stop*SamplesPerFrame,Samples)-(Start*SamplesPerFrame);

   if (Plane.Channels<>2) or ((Offset+Count)>Plane.Frames) then begin
    raise EInvalidOp.Create('YuE2 decoder tile does not cover its output interval');
   end;

   for Channel:=0 to 1 do begin
    Move(Audio[(Channel*Plane.Frames)+Offset],result[(TPasLLMSizeInt(Channel)*Samples)+(Start*SamplesPerFrame)],Count*SizeOf(TPasLLMFloat));
   end;

  finally
   aLayers.Keep(nil,nil);
  end;

  Start:=Stop;

  if assigned(aProgress) then begin
   aProgress(((Start-1) div Core)+1,((Frames-1) div Core)+1);
  end;

 end;

end;

end.
